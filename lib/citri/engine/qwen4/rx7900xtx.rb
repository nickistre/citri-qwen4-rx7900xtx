require_relative 'rx7900xtx/base'
require_relative 'rx7900xtx/core'
require_relative 'rx7900xtx/models'
require_relative 'rx7900xtx/chat'
require_relative 'rx7900xtx/prompt_cache'

class Citri::Engine::Qwen4::RX7900XTX
  include Citri::OpenAI

  def self.valid_options
    {
      '-m, --model SPEC' => "#{Models::PRESETS.keys.join(' or ')}, downloaded from the Hugging Face Hub, or the first shard of a local GGUF (default #{Models::DEFAULT})",
      '--context-size N' => 'Context capacity in tokens (default 262144, or less to fit in GPU memory)',
      '--gpu INDEX' => 'Vulkan GPU index (default: an RX 7900 XTX, else another RDNA3 Radeon)',
      '--draft FILE' => 'Use this Q8_0 or BF16 DFlash2 drafter (default: the preset\'s, gufo-org\'s BF16)',
      '--disable-draft' => 'Decode without a drafter',
      '--mmproj FILE' => 'Accept images, encoded with this vision projector GGUF (default: the preset\'s)',
      '--disable-vision' => 'Accept no images',
      '--looped FILE' => 'Use the three-pass Qwen4 adapter (.safetensors, default off)',
      '--enable-langfix' => 'Apply LangFix v4 to answer tokens (default off)',
      '--model-id NAME' => 'Model ID reported by the API (default: the GGUF general.name)',
      '--max-output-tokens N' => 'Output token cap (default remaining context)',
      '--seed N' => 'Sampling seed (default random per request)',
      '--reasoning LEVEL' => "Qwen4 effort: #{Sampling::EFFORTS.join(', ')} (default #{Sampling::DEFAULT_EFFORT})",
      '--temperature N' => 'Sampling temperature (default 1.0, or 0.7 with reasoning off; 0 for greedy)',
      '--reasoning-temperature N' => 'Temperature during reasoning (defaults to --temperature)',
      '--top-p P' => 'Nucleus probability (default 0.95, or 0.80 with reasoning off)',
      '--top-k K' => 'Candidate count from 1 to 64 (default 20)',
      '--min-p P' => 'Minimum probability relative to the most likely token (default 0)',
      '--presence-penalty N' => 'Presence penalty for recent tokens (default 0, or 1.5 with reasoning off)',
      '--repetition-penalty N' => 'Repetition penalty for recent tokens (default 1)',
      '--parallel N' => 'Requests that take turns; more wait (default 1)',
      '--gpu-sessions N' => 'Sessions kept in GPU memory (default: as many as fit beside the image encoder)',
      '--cache-sessions N' => 'Deprecated, has no effect: --cache-size alone limits the prompt cache',
      '--cache-storage MODE' => 'Prompt cache storage: file or ram (default ram)',
      '--cache-size MIB' => 'Prompt cache budget in MiB (default 4096)',
      '--cache-dir DIR' => 'Directory of the persistent prompt cache (default off)',
      '--cache-disk MIB' => 'Persistent prompt cache limit in MiB, needs --cache-dir (default 0 = off, -1 = no limit)',
      '--enable-cache-disk-shared' => 'Apply --cache-disk to every *.pcache-* file in --cache-dir, llama-server\'s included (default off)',
      '--cache-min-checkpoints N' => 'Write a session to disk whole before --cache-size leaves it fewer than N checkpoints (default 1, -1 = all, 0 = never)'
    }
  end

  # OpenAI and llama-server reasoning_effort values without a Qwen4 level.
  EFFORT_ALIASES = {'none'=>'off', 'minimal'=>'off', 'medium'=>'high'}.freeze

  attr_reader :model_id, :context_size, :default_seed, :max_output_tokens, :parallel

  # Options arrive as strings from the command line; Ruby callers may pass
  # numbers and symbols.
  def initialize(model: Models::DEFAULT, context_size: nil, gpu: nil, draft: nil, vision: nil, mmproj: nil, looped: nil, langfix: false, model_id: nil,
                 max_output_tokens: nil, seed: nil, reasoning: Sampling::DEFAULT_EFFORT, temperature: nil, reasoning_temperature: nil,
                 top_p: nil, top_k: nil, min_p: nil, presence_penalty: nil, repetition_penalty: nil, parallel: 1, gpu_sessions: nil,
                 cache_sessions: nil, cache_storage: :ram, cache_size: 4096,
                 cache_dir: nil, cache_disk: 0, cache_disk_shared: false, cache_min_checkpoints: 1)
    cache_disk = integer('cache-disk', cache_disk)
    raise ArgumentError, 'cache-disk must be -1 or more' if cache_disk < -1
    raise ArgumentError, '--cache-disk needs --cache-dir' if !cache_disk.zero? && !cache_dir
    raise ArgumentError, 'cache-disk-shared must be enabled or disabled' unless [true, false].include?(cache_disk_shared)
    cache_min_checkpoints = integer('cache-min-checkpoints', cache_min_checkpoints)
    raise ArgumentError, 'cache-min-checkpoints must be -1 or more' if cache_min_checkpoints < -1
    unless cache_disk.zero? || PromptCache.method_defined?(:open_disk)
      raise ArgumentError, '--cache-disk needs a citri core with PromptCache#open_disk'
    end
    explicit = !context_size.nil?
    requested = explicit ? integer('context-size', context_size) : DEFAULT_CONTEXT
    raise ArgumentError, 'context-size must be positive' unless requested.positive?
    raise ArgumentError, 'draft must be a file, enabled or disabled' unless [nil, true, false].include?(draft) || draft.is_a?(String)
    raise ArgumentError, 'vision must be enabled or disabled' unless [nil, true, false].include?(vision)
    model, draft, mmproj = Models.resolve(model, draft, vision, mmproj)
    gpu_index = integer('gpu', gpu) if gpu
    raise ArgumentError, 'GPU index must be nonnegative' if gpu_index&.negative?
    raise ArgumentError, 'draft file not found' if draft && !File.file?(draft)
    raise ArgumentError, 'mmproj file not found' if mmproj && !File.file?(mmproj)
    raise ArgumentError, 'langfix must be enabled or disabled' unless [true, false].include?(langfix)
    raise ArgumentError, "reasoning must be one of #{Sampling::EFFORTS.join(', ')}" unless Sampling::EFFORTS.include?(reasoning)
    @max_output_tokens = integer('max-output-tokens', max_output_tokens) if max_output_tokens
    raise ArgumentError, 'max-output-tokens must be positive' if @max_output_tokens && !@max_output_tokens.positive?
    @default_seed = integer('seed', seed) if seed
    @parallel = integer('parallel', parallel)
    raise ArgumentError, 'parallel must be positive' unless @parallel.positive?
    gpu_sessions = integer('gpu-sessions', gpu_sessions) if gpu_sessions
    raise ArgumentError, 'gpu-sessions must be positive' if gpu_sessions && !gpu_sessions.positive?
    raise ArgumentError, 'a looped adapter allows one of the --gpu-sessions' if looped && gpu_sessions.to_i > 1
    warn 'warning: --cache-sessions is deprecated and has no effect; --cache-size limits the prompt cache' if cache_sessions
    storage = cache_storage.to_sym
    raise ArgumentError, 'cache-storage must be file or ram' unless %i[file ram].include?(storage)
    budget = integer('cache-size', cache_size)
    raise ArgumentError, 'cache-size must be nonnegative' if budget.negative?
    @sampling_options = {temperature: temperature, reasoning_temperature: reasoning_temperature, top_p: top_p, min_p: min_p,
                         presence_penalty: presence_penalty, repetition_penalty: repetition_penalty}
                        .compact.transform_values { |v| Float(v) }
    @sampling_options[:top_k] = integer('top-k', top_k) if top_k
    @reasoning = reasoning
    @defaults = Sampling.new(reasoning: reasoning, draft: draft, **@sampling_options)
    @model = GGUF.new(model)
    requested = [requested, @model.metadata.fetch('qwen4exp.context_length', requested)].min unless explicit
    Generation.validate_model(@model, requested)
    @model_id = model_id || @model.metadata.fetch('general.name', File.basename(model, '.gguf'))
    @draft = draft
    @vocab = Vocab.open(model)
    @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
    specials = Vocab.specials(@vocab)
    @special_sizes = specials.to_h { |id, text, _| [id, text.bytesize] }
    # Longest first, the order in which llama.cpp matches them.
    @specials = Chat.index_specials(specials.sort_by { |_, text, _| -text.bytesize })
    @tool_start, @tool_end, @turn_end = %w[<tool_call> </tool_call> <|im_end|>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
    @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length')) if mmproj
    build = plan_memory(gpu_index, requested, explicit, looped, langfix)
    @context_size = build.capacity
    @cache = PromptCache.new(@model,@vocab,@context_size,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,
                             ram_mib:budget,storage:storage,images:@images,gpu_sessions:gpu_sessions,build:build)
    @cache.allocate(@defaults)
    if @images && (room = @cache.room_for_images) < @images.gpu_bytes
      @vision_off = "images are off: the image encoder needs #{@images.gpu_bytes / 2**20} MiB of GPU memory and " \
                    "#{room / 2**20} MiB are free"
      warn "warning: #{@vision_off}"
      @cache.disable_images
      @images.close
      @images = nil
    end
    return if cache_disk.zero?
    # Image tokens stand for the image alone, so what the projector made of
    # them is part of what the files depend on.
    variant = "mmproj #{File.basename(mmproj)} #{File.size(mmproj)}" if mmproj
    @cache.open_disk(cache_dir, stem: File.basename(@model.path, '.gguf'), limit_mib: cache_disk, shared: cache_disk_shared,
                     min_checkpoints: cache_min_checkpoints, variant: variant)
  end

  DEFAULT_CONTEXT = 262_144

  # The graphs that fit (PromptCache.plan), with a warning when the context is
  # smaller than the default.
  def plan_memory(gpu_index, requested, explicit, looped, langfix)
    adapter = Weights.loop_adapter(looped) if looped
    available = Compute.vram_available(gpu_index)
    build = PromptCache.plan(requested, explicit: explicit, available: available, hint: @draft ? ' (or pass --disable-draft)' : '') do |capacity|
      PromptCache.build(@model, @draft, capacity, langfix: langfix, looped: adapter)
    end
    if build.capacity < requested
      warn "warning: the context is #{build.capacity} tokens, not #{requested}, to fit in GPU memory (#{available / 2**20} MiB free)"
    end
    build
  end
  private :plan_memory

  # The prompt cache, for the core's session files (POST /slots).
  def prompt_cache = @cache

  def close
    @cache&.close
    @images&.close
    Vocab.close(@vocab) if @vocab
  end

  def properties
    {model_path: File.basename(@model.path),
     modalities: {vision: !!@images, audio: false, video: false},
     chat_template: @model.metadata['tokenizer.chat_template'],
     chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
     default_generation_settings: {n_ctx: @context_size, params: {reasoning_effort: @reasoning, seed: @default_seed || -1,
       n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
       top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
       presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
  end

  # images: the request's image bytes by index (Images#ids), encoded only
  # if prefill reaches them. text and offset: a chat's rendered prompt, and
  # where its tokens start in it, for the prompt cache.
  Prepared = Struct.new(:ids, :sampling, :conversation, :thinking, :images, :text, :offset) do
    def prompt_tokens = ids.size
  end

  def prepare(request)
    data = request.data
    if request.chat
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      effort = @reasoning
      effort = kwargs['enable_thinking'] ? 'high' : 'off' if kwargs.key?('enable_thinking')
      effort = EFFORT_ALIASES.fetch(data['reasoning_effort'], data['reasoning_effort']) if data['reasoning_effort']
    end
    sampling = Sampling.new(reasoning: effort, draft: @draft, **@sampling_options.merge(request.sampling))
    conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto')) if request.chat
    sampling = ForcedToken.new(sampling, @tool_start) if conversation&.required?
    text = request.chat ? conversation.prompt(sampling) : data['prompt']
    raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
    return Prepared.new(Vocab.tokens(@vocab, text), sampling, nil, false, {}) unless request.chat
    # Only what follows the beginning of an earlier prompt needs tokenizing.
    known, size = request.reuse ? @cache.known_tokens(text) : [[], 0]
    ids = known + Chat.tokens(@vocab, @specials, text, start: size)
    limit = ids.index(Images::TOKEN) unless conversation.images.empty?
    ids, images = with_images(ids, conversation.images)
    offset = Chat::Offsets.new(@vocab, @specials, @special_sizes, text, ids, known: known.size, size: size, limit: limit)
    Prepared.new(ids, sampling, conversation, effort != 'off', images, text, offset)
  end

  # Reasoning runs until </think>; a <tool_call> block in the answer becomes
  # a function call when the request has tools.
  def complete(prepared, request, limit, timings)
    ids, conversation, thinking = prepared.ids, prepared.conversation, prepared.thinking
    stops = request.stops
    field = thinking ? :reasoning_content : :content
    emit = proc { |s| yield field,s }
    output = Output.new(stops, &emit)
    call_bytes = nil
    calls = 0
    with_images_of(prepared) { catch(:stop) do
      @cache.generate(ids, limit, sampling: prepared.sampling, seed: request.seed, reuse: request.reuse,
                      system_end: system_end(prepared),
                      text: prepared.text, offset: prepared.offset, timings: timings) do |id|
        timings.record_token
        if call_bytes && id == @tool_end
          body = call_bytes.force_encoding('UTF-8').scrub
          if (call = conversation.parse_call(body) { |problem| log_tool_call(request, problem) })
            yield :tool_calls, [call.merge(index: calls)]
            calls += 1
          else
            throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
          end
          call_bytes = nil
        elsif call_bytes
          call_bytes << Vocab.piece(@vocab,id)
        elsif id == @tool_start && !thinking && conversation && !conversation.tools.empty?
          output.finish
          output = Output.new(stops, &emit)
          call_bytes = +''.b
        elsif thinking && id == @end_thinking
          output.finish
          field = :content
          thinking = false
          output = Output.new(stops, &emit)
        else
          if (id == @tool_start || id == @tool_end) && conversation && !conversation.tools.empty?
            log_tool_call(request, "stray #{id == @tool_start ? '<tool_call>' : '</tool_call>'} in the #{thinking ? 'reasoning' : 'answer'}")
          end
          throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
        end
      end
      log_tool_call(request, 'unterminated call') if call_bytes
      throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
      output.finish
      if timings.predicted_n == limit
        'length'
      elsif calls.positive?
        'tool_calls'
      else
        'stop'
      end
    end }
  end

  private

  # One line for each tool call the model got wrong; the server adds the
  # request to it.
  def log_tool_call(request, problem) = request.errors.puts("tool call: #{problem}")

  # The tokens up to the end of the system messages that a chat starts with:
  # that of the template, with the effort and the tools, and the client's.
  # Only the template's <|im_end|> is that token, not one in a message.
  def system_end(prepared)
    return unless prepared.conversation
    prepared.ids.each_index.lazy.select { |i| prepared.ids[i] == @turn_end }.first(prepared.conversation.system_turns).last&.succ
  end

  def integer(name, value)
    value.is_a?(Integer) ? value : Integer(value, 10)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be an integer"
  end

  # Each <|image_pad|> of an image part becomes that image's tokens.
  # Returns the IDs with each image's tokens in place of its marker, and the
  # images' bytes by index. Images are only tokenized here; the prompt cache
  # encodes those that prefill reaches.
  def with_images(ids, images)
    return [ids, {}] if images.empty?
    raise ArgumentError, @vision_off || 'images need a server started with --mmproj' unless @images
    raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
    pending = {}
    expanded = images.map do |bytes|
      index, tokens = @images.ids(bytes)
      pending[index] = bytes
      tokens
    end
    [ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }, pending]
  end

  def with_images_of(prepared, &generation)
    return yield unless @images
    @images.with(prepared.images, &generation)
  end
end
