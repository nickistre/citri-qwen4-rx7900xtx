require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citri/engine/qwen4/rx7900xtx/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_writer :sampling
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def use(_slot); end
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil, from: 0)
      if stored_tokens
        @rows[from,n-from] = Marshal.load(data.first)
      else
        data << Marshal.dump(@rows[from...n])
      end
    end
  end

  def setup
    @sampling = Citri::Engine::Qwen4::RX7900XTX::Sampling.new
  end

  def test_prefill_batch_is_the_same_for_every_model
    assert_equal 4096, Citri::Engine::Qwen4::RX7900XTX::Qwen4.prefill_batch
    assert_equal 128, Citri::Engine::Qwen4::RX7900XTX::Qwen4.prefill_batch(looped: true)
  end

  def test_batches_are_powers_of_two
    [0,3,768,8192].each do |batch|
      error = assert_raises(ArgumentError) { Citri::Engine::Qwen4::RX7900XTX::Qwen4.new(nil,[],1,batch:batch) }
      assert_match(/power of two/, error.message)
    end
  end

  def test_vulkan_kv_chunks
    skip unless ENV['CITRI_VULKAN_MODEL'] && defined?(Citri::Engine::Qwen4::RX7900XTX::Compute::Context)
    vk = Citri::Engine::Qwen4::RX7900XTX::Compute
    io = Citri::SpillFile.open
    vk.open(4096,File.expand_path('../build/prepare.spv',__dir__)) do |ctx,arena|
      # A final partial chunk and a nonzero file offset exercise both cursors.
      bytes = (1..37).to_a.pack('L*')
      arena[0,bytes.size] = bytes
      vk.check(vk.upload(ctx))
      vk::TransferArena.new(ctx,[[0,16]])
      vk.transfer_kv(ctx,0,0,64,bytes.size,io.fileno,11,false)
      assert_equal bytes,io.pread(bytes.size,11)
      vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true)
      assert_equal bytes,vk.transfer_kv(ctx,512,0,64,bytes.size,nil,nil,false)
      io.truncate(11+bytes.size-1)
      assert_raises(IOError) { vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true) }
    end
  ensure
    io&.close
  end

  def test_vulkan_session_restore
    path = ENV['CITRI_VULKAN_MODEL']
    skip unless path && defined?(Citri::Engine::Qwen4::RX7900XTX::Compute::Context)
    [[:file,1],[:ram,1],[:ram,2]].each do |storage,gpu_sessions|
      c = Citri::Engine::Qwen4::RX7900XTX::PromptCache.new(Citri::Engine::Qwen4::RX7900XTX::GGUF.new(path),nil,4096,storage:storage,gpu_sessions:gpu_sessions)
      # Exercise a full prompt batch and a tail before switching sessions.
      a = Array.new(69) { |i| 100+i }
      assert_equal 0,warm(c,a)
      target = c.instance_variable_get(:@target)
      expected = [a.last,3].map { |id| target.step(id) }
      assert_equal 0,warm(c,a.reverse)
      session = c.instance_variable_get(:@sessions).first
      # With two on the GPU, the other session stays there.
      gpu_sessions > 1 ? assert_nil(session) : assert_equal(target.kv_bytes(a.size+1),session.pieces.map(&:last).sum(&:bytes))
      # First restore a shorter prefix, then the live end of the sequence.
      assert_equal a.size-1,warm(c,a)
      assert_equal expected.first,target.step(a.last)
      assert_equal a.size-1,warm(c,a.reverse)
      assert_equal a.size,warm(c,a+[3])
      assert_equal expected.last,target.step(3)
    ensure
      c&.close
    end
  end

  # The recurrent state and the K/V come back from a file as they were, in
  # another cache.
  def test_vulkan_restore_from_disk
    path = ENV['CITRI_VULKAN_MODEL']
    skip unless path && defined?(Citri::Engine::Qwen4::RX7900XTX::Compute::Context)
    a = Array.new(69) { |i| 100+i }
    [[:file,1],[:ram,1],[:ram,2]].each do |storage,gpu_sessions|
      Dir.mktmpdir do |dir|
        open = lambda do
          c = Citri::Engine::Qwen4::RX7900XTX::PromptCache.new(Citri::Engine::Qwen4::RX7900XTX::GGUF.new(path),nil,4096,storage:storage,gpu_sessions:gpu_sessions)
          c.allocate(@sampling)
          c.open_disk(dir,stem:'test',limit_mib:-1)
          c
        end
        c = open.call
        assert_equal 0,warm(c,a)
        target = c.instance_variable_get(:@target)
        expected = [a.last,3].map { |id| target.step(id) }
        assert_equal 0,warm(c,a.reverse)
        c.close
        assert_equal 2,Dir.children(dir).size
        c = open.call
        # First from a checkpoint in the middle, then from the end.
        assert_equal a.size-1,warm(c,a+[3])
        target = c.instance_variable_get(:@target)
        c.send(:restore,a.size-1)
        assert_equal expected,[a.last,3].map { |id| target.step(id) }
        assert_equal a.size-1,warm(c,a.reverse)
      ensure
        c&.close
      end
    end
  end

  # The default context shrinks to what fits; an explicit one doesn't.
  def test_context_is_planned_to_fit
    cache = Citri::Engine::Qwen4::RX7900XTX::PromptCache
    size = Struct.new(:capacity) { def bytes = (1000 << 20) + capacity*11_000 }
    plan = ->(tokens,mib,explicit) { cache.plan(tokens,explicit:explicit,available:mib << 20) { |n| size.new(n) }.capacity }
    assert_equal 262_144, plan.(262_144,3850,false)
    capacity = plan.(262_144,2000,false)
    assert_equal 0, capacity % cache::STEP
    room = (2000 << 20) - cache::MARGIN
    assert_operator size.new(capacity).bytes, :<=, room
    assert_operator size.new(capacity+cache::STEP).bytes, :>, room
    assert_equal 4096, plan.(262_144,1150,false)
    assert_match(/too little/, assert_raises(RuntimeError) { plan.(262_144,1100,false) }.message)
    # No margin when explicit.
    assert_equal 90_000, plan.(90_000,1945,true)
    assert_match(/up to \d+ tokens fit/, assert_raises(RuntimeError) { plan.(90_000,1900,true) }.message)
    assert_match(/no context fits/, assert_raises(RuntimeError) { plan.(90_000,900,true) }.message)
  end

  def test_tails_split_any_remainder
    graph = Citri::Engine::Qwen4::RX7900XTX::Qwen4PromptGraph
    [4096,2048].each do |batch|
      modes = graph.tail_modes(batch)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_equal slots.uniq, slots
      mode = Citri::Engine::Qwen4::RX7900XTX::Compute::Mode
      assert_equal widths.map { |w| mode.prefill(w) }, slots
      # Largest first, each at most once, leaves at most one token for the
      # one-row schedule.
      (0...batch).each do |n|
        assert_operator widths.reduce(n) { |left,w| left >= w ? left-w : left }, :<=, 1
      end
    end
  end

  # Checkpoints thin out with distance from the tail. The kept set stays valid
  # as the tail advances, so a dropped position is never needed again, and a
  # rewind of d tokens re-prefills at most max(SPACING, GROWTH*d) tokens.
  def test_checkpoints_thin_out_geometrically_from_the_tail
    spacing = Citri::Engine::Qwen4::RX7900XTX::PromptCache::SPACING
    growth = Citri::Engine::Qwen4::RX7900XTX::PromptCache::GROWTH
    thin = Citri::Engine::Qwen4::RX7900XTX::PromptCache.method(:thin_checkpoints)
    {32 => 12, 128 => 16}.each do |blocks,limit|
      set = []
      tails = (1..blocks).flat_map { |i| [i*spacing-1234, i*spacing] }
      tails.each do |tail|
        kept = thin.(set,tail)
        assert_empty kept - set
        set = kept << tail
        # Every later tail accepts the current set without changes.
        assert_equal set - [tail], thin.(set - [tail],tail) if tail == tails.last
      end
      tail = tails.last
      assert_operator set.size, :<=, limit
      (spacing...tail).step(997) do |r|
        nearest = ([0] + set.select { |n| n <= r }).max
        assert_operator r-nearest, :<=, [spacing, growth*(tail-r)].max
      end
    end
  end

  def with_cache(ram_mib: 8192)
    cache = Citri::Engine::Qwen4::RX7900XTX::PromptCache.new(nil,nil,32768,ram_mib:ram_mib)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    q = Citri::Engine::Qwen4::RX7900XTX
    q::PromptCache.stub(:build, q::PromptCache::Build.new(32768)) { q::Qwen4Verifier.stub(:open, open) { yield cache } }
  ensure
    cache.close
  end

  def warm(cache, ids, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse)
    cache.cached_tokens
  end

  def test_sessions_restore_exact_rows
    with_cache do |cache|
      %w[A B C D E].each { |k| assert_equal 0,warm(cache,[k,2,3]) }
      %w[A C B E D].each { |k| assert_equal 2,warm(cache,[k,2,3]) }
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3])
      assert_equal 2,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,2,3])
      assert_equal 0,warm(cache,[1,2,3])
    end
  end

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citri::Engine::Qwen4::RX7900XTX::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end
end
