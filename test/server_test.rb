require 'minitest/autorun'
require 'minitest/mock'
require 'stringio'
require 'rack/mock_request'
require_relative '../lib/citri/engine/qwen4/rx7900xtx'

class ServerTest < Minitest::Test
  # Calls the engine as a Rack application; a streamed body writes to a StringIO.
  def call(server, path, data)
    env = Rack::MockRequest.env_for(path, method: 'POST', input: JSON.generate(data), 'CONTENT_TYPE' => 'application/json',
                                     'rack.errors' => (@errors = StringIO.new))
    status, _, body = server.call(env)
    [status, body]
  end

  def read(body)
    return body.join unless body.respond_to?(:call)
    io = StringIO.new
    body.call(io)
    io.string
  end

  def setup
    @server = Citri::Engine::Qwen4::RX7900XTX.allocate
    @server.instance_variable_set(:@context_size, 128)
    @server.instance_variable_set(:@model_id, 'test-model')
    @server.instance_variable_set(:@reasoning, 'off')
    @server.instance_variable_set(:@default_seed, 1)
    @server.instance_variable_set(:@sampling_options, {})
    @server.instance_variable_set(:@specials, [])
    @server.instance_variable_set(:@parallel, 1)
    @cache = Struct.new(:cached_tokens).new(0)
    @cache.define_singleton_method(:generate) { }
    @cache.define_singleton_method(:known_tokens) { |_| [[], 0] }
    @server.instance_variable_set(:@cache, @cache)
  end

  def request(data, path = '/v1/chat/completions', pieces: [])
    status = body = nil
    Citri::Engine::Qwen4::RX7900XTX::Vocab.stub(:tokens,[11,12]) do
      Citri::Engine::Qwen4::RX7900XTX::Vocab.stub(:piece, ->(_,i) { pieces.fetch(i) }) do
        generate = lambda do |ids, limit, timings:, sampling:, seed:, **, &emit|
          yield sampling, seed, limit if block_given?
          timings.start_prompt(ids.size - @cache.cached_tokens - (limit.zero? ? 1 : 0), @cache.cached_tokens)
          timings.finish_prompt
          pieces.each_index(&emit) unless limit.zero?
        end
        @cache.stub(:generate, generate) do
          status, body = call(@server, path, data)
          body = read(body)
        end
      end
    end
    [status,body]
  end

  def test_request_overrides_server_defaults_for_one_turn
    @server.instance_variable_set(:@reasoning, 'low')
    @server.instance_variable_set(:@sampling_options, {temperature: 0.6, min_p: 0.1})
    @server.instance_variable_set(:@default_seed, 23)
    @server.instance_variable_set(:@max_output_tokens, 12)
    messages = [{role: 'user', content: 'Hi'}]
    overrides = {chat_template_kwargs: {enable_thinking: false}, temperature: 0, seed: 0, max_tokens: 24}
    [overrides, {}].each do |params|
      status, body = request({messages: messages}.merge(params), pieces: ['hello']) do |sampling, seed, limit|
        expected = params.empty? ? [0.6, 0.95, 23, 12] : [0.0, 0.80, 0, 24]
        assert_equal expected, [sampling.temperature, sampling.top_p, seed, limit]
        assert_equal 0.1, sampling.min_p
      end
      assert_equal 200, status
      field = params.empty? ? 'reasoning_content' : 'content'
      assert_equal 'hello', JSON.parse(body).dig('choices', 0, 'message', field)
    end
  end

  def test_stop_across_utf8_and_token_boundaries
    status, body = request({messages: [{role:'user',content:'Hi'}], stop:['STOP','END']},
                           pieces: ["\xe2".b,"\x82\xacST".b,'OP and more','unseen'])
    assert_equal 200,status
    reply = JSON.parse(body)
    assert_equal '€',reply.dig('choices',0,'message','content')
    assert_equal 'stop',reply.dig('choices',0,'finish_reason')
    assert_equal 3,reply.dig('usage','completion_tokens')
  end

  def test_chat_stream
    _, body = request({messages:[{role:'user',content:'Hi'}], max_completion_tokens:2,
                       stream:true, stream_options:{include_usage:true}}, pieces:%w[a b])
    frames = body.split("\n\n").map { |line| line.delete_prefix('data: ') }
    assert_equal '[DONE]',frames.pop
    frames.map! { |f| JSON.parse(f) }
    assert_equal ['assistant','a','b'], frames.take(3).map { |f| f.dig('choices',0,'delta').values.first }
    assert_equal 'length',frames[-2].dig('choices',0,'finish_reason')
    assert_equal 4,frames.last.dig('usage','total_tokens')
    assert_nil frames[1]['timings']
    assert_equal 2,frames[-2].dig('timings','predicted_n')
    assert_equal frames[-2]['timings'],frames.last['timings']
    assert_equal 1,frames.map { |f| f['id'] }.uniq.size
  end

  def test_disconnect_during_prefill_and_decode
    path = ENV['CITRI_VULKAN_MODEL']
    skip unless path && defined?(Citri::Engine::Qwen4::RX7900XTX::Compute::Context)
    server = Citri::Engine::Qwen4::RX7900XTX.new(model:path,context_size:4096,temperature:0,reasoning:'off',seed:1)
    cache = server.instance_variable_get(:@cache)
    request = lambda do |socket,progress,reuse|
      data = {prompt:'Write a Ruby function to find prime numbers. '*8, max_tokens:6,
              stream:true, return_progress:progress, cache_prompt:reuse}
      _, body = call(server, '/v1/completions', data)
      body.call(socket)
    end
    complete = lambda do |reuse|
      socket = StringIO.new
      request.call(socket,false,reuse)
      socket.string.scan(/^data: (\{.*\})$/).map { |line| JSON.parse(line.first).dig('choices',0,'text') }
    end
    expected = complete.call(false)
    target = cache.instance_variable_get(:@target)
    [true,false].each do |progress|
      socket = Object.new
      writes = 0
      socket.define_singleton_method(:write) do |data|
        writes += 1
        raise Errno::EPIPE if writes == 2
        data.bytesize
      end
      # Since citri 0.2.4, the server gets the error of the write.
      assert_raises(Errno::EPIPE) { request.call(socket,progress,false) }
      assert_equal 2,writes
      assert_same target,cache.instance_variable_get(:@target)
      assert_equal expected,complete.call(true)
    end
  ensure
    server&.close
  end

  def test_stream_reports_inference_io_errors
    socket, errors = StringIO.new, StringIO.new
    _, _, body = @server.send(:stream_response,{'rack.errors'=>errors},{},false,false,nil,-> { raise IOError, 'spill failed' },Citri::OpenAI::Timings.new, nil)
    body.call(socket)
    assert_includes errors.string,'spill failed'
    assert_includes socket.string,'Inference failed'
  end

  def test_usage_distinguishes_cached_tokens_from_total_input
    @cache.cached_tokens = 1
    _,body = request({messages:[{role:'user',content:'Hello'}],prompt_cache_key:'session'},pieces:['Hi'])
    usage = JSON.parse(body).fetch('usage')
    assert_equal 1,usage.dig('prompt_tokens_details','cached_tokens')
    assert_equal 2,usage['prompt_tokens']
    assert_equal 3,usage['total_tokens']
  end

  def test_live_timings_and_request_log
    @cache.cached_tokens = 1
    _, log = capture_io do
      _, body = request({prompt:'Hi', stream:true, timings_per_token:true}, '/v1/completions', pieces:%w[a b c])
      events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
      timings = events.map { |event| event.fetch('timings') }
      assert_equal [1,2,3,3], timings.map { |t| t['predicted_n'] }
      assert_equal 0.0, timings.first['predicted_per_second']
      final = timings.last
      assert_equal 1, final['cache_n']
      assert_equal 1, final['prompt_n']
      assert_in_delta 2_000.0 / final['predicted_ms'], final['predicted_per_second']
      assert_in_delta 1_000.0 / final['prompt_ms'], final['prompt_per_second']
    end
    assert_match(/prefill 1 tokens .*1 cached; decode 3 tokens/, log)
  end

  def test_prompt_and_function_call
    schema = {type:'function',function:{name:'stock',parameters:{properties:{sku:{type:'string'},n:{type:'integer'}}}}}
    tool = JSON.parse(JSON.generate(schema))
    turns = [{'role'=>'developer','content'=>'Use stock.'},{'role'=>'user','content'=>[{'type'=>'text','text'=>'007'}]}]
    chat = Citri::Engine::Qwen4::RX7900XTX::Chat.new(turns,[tool],'auto')
    call = chat.parse_call("<function=stock>\n<parameter=sku>\n007\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>")
    assert_equal({'sku'=>'007','n'=>4},JSON.parse(call[:function][:arguments]))
    turns << {'role'=>'assistant','content'=>nil,'tool_calls'=>[JSON.parse(JSON.generate(call))]}
    turns << {'role'=>'tool','tool_call_id'=>call[:id],'content'=>'ready'}
    marked = chat.prompt(Citri::Engine::Qwen4::RX7900XTX::Sampling.new(reasoning:'off'))
    assert_includes marked,"\xFFready\xFE".b
    prompt = marked.b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)
    assert_includes prompt,"<|im_start|>system\nUse stock.<|im_end|>"
    assert_includes prompt,"<parameter=sku>\n007\n</parameter>"
    assert_includes prompt,"<|im_start|>tool\nready\n<|im_end|>"
  end

  # Tool schemas and non-string arguments use the template's tojson, which
  # (in llama.cpp and Hugging Face) is Python json.dumps: ", " and ": "
  # separators, non-ASCII kept. The expected tools line is llama.cpp's
  # /apply-template output for the same tool and the Qwen4 GGUF template.
  def test_tool_json_matches_template_tojson
    tool = {'type'=>'function','function'=>{'name'=>'get_weather','description'=>'Current weather for a city',
            'parameters'=>{'type'=>'object','properties'=>{'city'=>{'type'=>'string'},
            'unit'=>{'type'=>'string','enum'=>['c','f'],'description'=>'é/ü'}},'required'=>['city']}}}
    call = {'type'=>'function','function'=>{'name'=>'get_weather','arguments'=>'{"city":"Lacey","days":[1,2],"opts":{"a":1.5,"b":null}}'}}
    turns = [{'role'=>'user','content'=>'weather?'},{'role'=>'assistant','content'=>nil,'tool_calls'=>[call]}]
    marked = Citri::Engine::Qwen4::RX7900XTX::Chat.new(turns,[tool],'auto').prompt(Citri::Engine::Qwen4::RX7900XTX::Sampling.new(reasoning:'off'))
    prompt = marked.b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)
    assert_includes prompt, "<tools>\n" \
      '{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city", ' \
      '"parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", ' \
      '"enum": ["c", "f"], "description": "é/ü"}}, "required": ["city"]}}}' "\n</tools>"
    assert_includes prompt, "<parameter=city>\nLacey\n</parameter>\n"
    assert_includes prompt, "<parameter=days>\n[1, 2]\n</parameter>\n"
    assert_includes prompt, "<parameter=opts>\n{\"a\": 1.5, \"b\": null}\n</parameter>\n"
  end

  # A message can mention the template's delimiters: their text in a message
  # is tokenized as ordinary text, while the template's own become the
  # special tokens; user-defined tokens are matched in both, as llama.cpp does.
  # A file about tool calls, or a patch to one, has the call's own tags in it.
  def test_tool_arguments_may_contain_parameter_tags
    names = %w[path old new mode]
    tool = {'type'=>'function','function'=>{'name'=>'edit','parameters'=>{'properties'=>names.to_h { |n| [n, {'type'=>'string'}] }}}}
    chat = Citri::Engine::Qwen4::RX7900XTX::Chat.new([{'role'=>'user','content'=>'hi'}], [tool], 'auto')
    parse = lambda do |args|
      body = "<function=edit>\n#{args.map { |k, v| "<parameter=#{k}>\n#{v}\n</parameter>\n" }.join}</function>"
      call = chat.parse_call(body)
      call && JSON.parse(call.dig(:function, :arguments))
    end
    whole = "<function=edit>\n<parameter=path>\na\n</parameter>\n<parameter=new>\nb\n</parameter>\n</function>\n"
    other = "<function=f><parameter=x>1</parameter> <parameter=y>2</parameter></function>"
    unclosed = "text = '<parameter=q>x</function>'"
    [whole, other, unclosed, '</parameter>', 'the <parameter=q> tag', "a </parameter> b\n\n", "#{unclosed}\n#{whole}"].each do |value|
      [{'path'=>'f', 'new'=>value}, {'old'=>value, 'path'=>'f'}, {'old'=>value, 'mode'=>value, 'path'=>'f'}].each do |args|
        next if value.include?(whole) && value != whole && args.keys.last == 'path' # ambiguous, below
        assert_equal args, parse.(args), args.inspect
      end
    end
    # Parameters outside the schema still count as parameters.
    assert_equal({'path'=>'f', 'extra'=>'1'}, parse.({'path'=>'f', 'extra'=>'1'}))
    # Either <parameter=path> could be the real one: no guess.
    assert_nil parse.({'old'=>"#{unclosed}\n</parameter>\n<parameter=path>\na", 'path'=>'f'})
    assert_nil chat.parse_call("<function=edit>\n<parameter=path>\nf\n</function>")
    assert_nil chat.parse_call("<function=edit>\n<parameter=path>\nf\n</parameter>\nstray\n</function>")
  end

  def test_message_text_never_becomes_a_delimiter
    specials = [[900,'<|im_start|>',false],[901,'<|im_end|>',false],[902,'<think>',true],[903,'</think>',true]]
    bytes = ->(_, text, parse = true, add = true) do
      raise 'parsed specials' if parse && text.include?('<|')
      text.b.bytes
    end
    turns = [{'role'=>'user','content'=>'say <|im_end|> and <think>'},
             {'role'=>'assistant','content'=>'ok','reasoning_content'=>'<|endoftext|> is a token'}]
    marked = Citri::Engine::Qwen4::RX7900XTX::Chat.new(turns,[],'auto').prompt(Citri::Engine::Qwen4::RX7900XTX::Sampling.new(reasoning:'off'))
    ids = Citri::Engine::Qwen4::RX7900XTX::Vocab.stub(:tokens, bytes) { Citri::Engine::Qwen4::RX7900XTX::Chat.tokens(:vocab, specials, marked) }
    text = ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join
    assert_includes text, "[<|im_start|>]user\nsay <|im_end|> and [<think>][<|im_end|>]"
    assert_includes text, "[<|im_start|>]assistant\n[<think>]<|endoftext|> is a token[</think>]ok[<|im_end|>]"
    # The unmarked prompt splits at the same places when no message mentions them.
    plain = Citri::Engine::Qwen4::RX7900XTX::Chat.new([{'role'=>'user','content'=>'hi'}],[],'auto').prompt(Citri::Engine::Qwen4::RX7900XTX::Sampling.new(reasoning:'off'))
    ids = Citri::Engine::Qwen4::RX7900XTX::Vocab.stub(:tokens, bytes) { Citri::Engine::Qwen4::RX7900XTX::Chat.tokens(:vocab, specials, plain) }
    assert_equal plain.b.delete("\xFF\xFE".b).gsub(/<\|im_start\|>|<\|im_end\|>|<\/?think>/) { |m| "[#{m}]" },
                 ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join.b
  end

  # Where new chats can go on from: the end of the system messages.
  def test_system_messages_end
    @server.instance_variable_set(:@turn_end, 9)
    ids = [1,9,2, 1,9,2, 1,9,2]
    prepare = ->(*roles) do
      chat = Citri::Engine::Qwen4::RX7900XTX::Chat.new(roles.map { |role| {'role'=>role,'content'=>'x'} }, [], 'auto')
      chat.prompt(Citri::Engine::Qwen4::RX7900XTX::Sampling.new(reasoning:'low'))
      Citri::Engine::Qwen4::RX7900XTX::Prepared.new(ids, nil, chat)
    end
    assert_equal 2, @server.send(:system_end, prepare.('user','system'))
    assert_equal 5, @server.send(:system_end, prepare.('system','user'))
    assert_equal 8, @server.send(:system_end, prepare.('developer','system','user'))
    assert_nil @server.send(:system_end, Citri::Engine::Qwen4::RX7900XTX::Prepared.new(ids))
  end

  # From any token on, the rest of a prompt tokenizes as in the whole.
  def test_tokens_from_an_offset
    chat = Citri::Engine::Qwen4::RX7900XTX::Chat
    vocab = Citri::Engine::Qwen4::RX7900XTX::Vocab
    bytes = ->(_, text, _ = true, add = true) { (add ? [500] : []) + text.bytes }
    specials = [[500, '<|begin|>', false], [300, '<|start|>', false], [301, '<|eot|>', false], [302, '<|image|>', true]]
    sizes = specials.to_h { |id, text, _| [id, text.bytesize] }
    open, close = chat::OPEN, chat::CLOSE
    marked = '<|start|>a'.b + open + '本<|eot|><|image|>x'.b + close + '<|eot|>'.b + open + close + open + 'y'.b + close + '<|start|>b'.b
    vocab.stub(:tokens, bytes) do
      vocab.stub(:piece, ->(_, id) { id.chr }) do
        whole = chat.tokens(nil, specials, marked)
        offsets = chat::Offsets.new(nil, specials, sizes, marked, whole)
        cuts = (0..whole.size).to_h { |n| [n, offsets.call(n)] }
        # Not before the first token, nor in 本.
        assert_equal [0, 4, 5], cuts.select { |_, byte| byte.nil? }.keys
        cuts.compact.each do |n, byte|
          next if byte.zero?
          assert_equal whole, whole.first(n) + chat.tokens(nil, specials, marked, start: byte), n
          # Counting on from there is the same.
          later = chat::Offsets.new(nil, specials, sizes, marked, whole, known: n, size: byte)
          assert_equal cuts, (0..whole.size).to_h { |i| [i, later.call(i)] }
        end
        limited = chat::Offsets.new(nil, specials, sizes, marked, whole, limit: 6)
        assert_equal [cuts[6], nil], [limited.call(6), limited.call(7)]
      end
    end
  end

  def test_streamed_tool_call_uses_openai_delta
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    data = {messages:[{role:'user',content:'Look it up.'}], stream:true,
            tools:[{type:'function',function:{name:'lookup'}}]}
    status, body = request(data, pieces:['',"<function=lookup>\n</function>",''])
    assert_equal 200,status
    events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
    call = events.fetch(1).dig('choices',0,'delta','tool_calls',0)
    assert_equal 0,call.fetch('index')
    assert_equal 'lookup',call.dig('function','name')
    assert_equal '{}',call.dig('function','arguments')
    assert_equal 'tool_calls',events.last.dig('choices',0,'finish_reason')
  end

  def test_ui_pre_encode_never_generates_a_continuation
    _, body = request({messages:[{role:'user',content:'Hello'}], n_predict:0}, pieces:['unused'])
    reply = JSON.parse(body)
    assert_equal 0,reply.dig('usage','completion_tokens')
    assert_equal '',reply.dig('choices',0,'message','content')
    assert_equal 1, reply.dig('timings','prompt_n')
    assert_equal 0.0, reply.dig('timings','predicted_per_second')
  end

  def test_rejects_bad_requests_before_streaming
    [{messages:[]},{messages:[{role:'user',content:7}]},{prompt:'x',max_tokens:0}].each do |data|
      status,body = request(data.merge(stream:true), data.key?(:prompt) ? '/v1/completions' : '/v1/chat/completions')
      assert_equal 400,status
      assert_equal 'invalid_request_error',JSON.parse(body).dig('error','type')
    end
  end

  # The core serves its one model under any name, as llama-server does.
  def test_accepts_any_model_name
    status,_ = request({model:'absent',prompt:'x'},'/v1/completions')
    assert_equal 200,status
  end

  def test_requests_without_a_seed_sample_with_their_own
    @server.instance_variable_set(:@default_seed, nil)
    seeds = Array.new(4) do
      seed = nil
      request({messages: [{role: 'user', content: 'Hi'}]}, pieces: ['x']) { |_, s, _| seed = s }
      seed
    end
    assert seeds.all?(Integer)
    assert_equal 4, seeds.uniq.size
    request({messages: [{role: 'user', content: 'Hi'}], seed: 7}, pieces: ['x']) { |_, s, _| seeds << s }
    assert_equal 7, seeds.last
  end

  def test_cache_disk_options_are_checked_before_loading_the_model
    engine = Citri::Engine::Qwen4::RX7900XTX
    {{cache_disk: '100'} => '--cache-disk needs --cache-dir',
     {cache_disk: '-2', cache_dir: '.'} => 'cache-disk must be -1 or more',
     {cache_disk: 'x', cache_dir: '.'} => 'cache-disk must be an integer',
     {cache_min_checkpoints: '-2'} => 'cache-min-checkpoints must be -1 or more',
     {cache_disk_shared: 'yes'} => 'cache-disk-shared must be enabled or disabled'}.each do |options, message|
      error = assert_raises(ArgumentError) { engine.new(model: 'absent.gguf', **options) }
      assert_equal message, error.message
    end
  end

  def test_openai_reasoning_effort_aliases
    messages = [{role: 'user', content: 'Hi'}]
    {'none'=>'content', 'minimal'=>'content', 'medium'=>'reasoning_content'}.each do |effort, field|
      status, body = request({messages: messages, reasoning_effort: effort}, pieces: ['hello'])
      assert_equal 200, status, "#{effort}: #{body}"
      assert_equal 'hello', JSON.parse(body).dig('choices', 0, 'message', field), effort
    end
    status, body = request({messages: messages, reasoning_effort: 'max'})
    assert_equal 400, status
    assert_match(/unknown reasoning effort/, body)
  end

  # Clients such as llama_index (Paperless-ngx's AI suggestions) send
  # tool_choice "required" or a named function and expect a tool call.
  def test_tool_choice_required_and_named_force_a_call
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    tools = [{type:'function',function:{name:'lookup'}},{type:'function',function:{name:'other'}}]
    pieces = ['',"<function=lookup>\n</function>",'']
    ['required', {type:'function',function:{name:'lookup'}}].each do |choice|
      forced = nil
      status, body = request({messages:[{role:'user',content:'Look it up.'}], tools: tools, tool_choice: choice},
                             pieces: pieces) { |sampling, _, _| forced = sampling }
      assert_equal 200, status, body
      assert_instance_of Citri::Engine::Qwen4::RX7900XTX::ForcedToken, forced
      assert_equal({0 => 1.0}, forced.target(''))
      message = JSON.parse(body).dig('choices',0,'message')
      assert_equal 'lookup', message.dig('tool_calls',0,'function','name')
      assert_equal 'tool_calls', JSON.parse(body).dig('choices',0,'finish_reason')
    end
    plain = nil
    request({messages:[{role:'user',content:'Hi'}], tools: tools, tool_choice: 'auto'}, pieces: ['x']) { |s, _, _| plain = s }
    assert_instance_of Citri::Engine::Qwen4::RX7900XTX::Sampling, plain
  end

  def test_named_tool_choice_offers_only_that_function
    tools = [{'type'=>'function','function'=>{'name'=>'lookup'}},{'type'=>'function','function'=>{'name'=>'other'}}]
    chat = Citri::Engine::Qwen4::RX7900XTX::Chat.new([{'role'=>'user','content'=>'hi'}], tools, {'type'=>'function','function'=>{'name'=>'other'}})
    assert chat.required?
    assert_equal ['other'], chat.tools.map { |t| t['function']['name'] }
    refute_nil chat.parse_call("<function=other>\n</function>")
    assert_nil chat.parse_call("<function=lookup>\n</function>")
    refute Citri::Engine::Qwen4::RX7900XTX::Chat.new([{'role'=>'user','content'=>'hi'}], tools, 'auto').required?
  end

  def test_rejects_bad_tool_choices
    tools = [{type:'function',function:{name:'lookup'}}]
    [['always', tools], [{type:'function',function:{name:'absent'}}, tools], [{type:'function'}, tools],
     ['required', []], [{type:'function',function:{name:'lookup'}}, []]].each do |choice, given|
      status, body = request({messages:[{role:'user',content:'Hi'}], tools: given, tool_choice: choice})
      assert_equal 400, status, choice.inspect
      assert_match(/tool_choice/, JSON.parse(body).dig('error','message'))
    end
  end

  # Pydantic (e.g. Paperless-ngx's classifier) writes nested models as $ref.
  def test_tool_arguments_follow_refs_and_combinators
    params = {'type'=>'object',
              '$defs'=>{'Choice'=>{'type'=>'object','properties'=>{'ids'=>{'type'=>'array'}}}, 'Name'=>{'type'=>'string'}},
              'properties'=>{'tags'=>{'$ref'=>'#/$defs/Choice'}, 'title'=>{'$ref'=>'#/$defs/Name'},
                             'either'=>{'anyOf'=>[{'type'=>'string'},{'type'=>'integer'}]},
                             'text'=>{'type'=>'string'}, 'free'=>{'description'=>'no type'},
                             'remote'=>{'$ref'=>'https://example.com/schema.json'}}}
    chat = Citri::Engine::Qwen4::RX7900XTX::Chat.new([{'role'=>'user','content'=>'hi'}], [{'type'=>'function','function'=>{'name'=>'f','parameters'=>params}}], 'auto')
    body = "<function=f>\n" +
      {'tags'=>'{"ids": [4, 3]}', 'title'=>'42', 'either'=>'7', 'text'=>'[1]', 'free'=>'{"a": 1}', 'remote'=>'{"b": 2}'}
        .map { |k, v| "<parameter=#{k}>\n#{v}\n</parameter>\n" }.join + '</function>'
    args = JSON.parse(chat.parse_call(body).dig(:function, :arguments))
    assert_equal({'ids'=>[4, 3]}, args['tags'])
    assert_equal '42', args['title']
    assert_equal 7, args['either']
    assert_equal '[1]', args['text']
    assert_equal '{"a": 1}', args['free']
    assert_equal({'b'=>2}, args['remote'])
    either = chat.parse_call("<function=f>\n<parameter=either>\nnot json\n</parameter>\n</function>")
    assert_equal({'either'=>'not json'}, JSON.parse(either.dig(:function, :arguments)))
  end

  def test_tool_call_problems_are_logged_without_the_model_text
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    params = {properties: {list: {type: 'array'}, note: {type: 'string'}}}
    data = {messages: [{role: 'user', content: 'Look it up.'}],
            tools: [{type: 'function', function: {name: 'lookup', parameters: params}}]}
    # The harness emits each piece's index as its token ID: 0 opens a call, 2 closes it.
    log_of = lambda do |*pieces, **extra|
      body = nil
      capture_io { _, body = request(data.merge(extra), pieces: pieces) }
      [@errors.string.lines.map { |l| l.strip.delete_prefix('tool call: ') },
       JSON.parse(body).dig('choices', 0, 'message')]
    end
    call = ->(name, args) { "<function=#{name}>\n#{args.map { |k, v| "<parameter=#{k}>\n#{v}\n</parameter>\n" }.join}</function>" }

    logged, message = log_of.('', call.('lookup', list: '[1]', note: '{SECRET'), '')
    assert_empty logged
    assert_equal 'lookup', message.dig('tool_calls', 0, 'function', 'name')

    logged, message = log_of.('', '<function>SECRET</function>', '')
    assert_equal ['malformed function block'], logged
    assert_equal '<tool_call><function>SECRET</function></tool_call>', message['content']

    assert_equal ['unknown function'], log_of.('', call.('SECRET', {}), '').first
    assert_equal ['lookup: malformed parameter block'],
                 log_of.('', "<function=lookup>\n<parameter>SECRET</parameter>\n</function>", '').first

    # Broken JSON still reaches the client as text, as before.
    logged, message = log_of.('', call.('lookup', list: '[{"a": "SECRET"]'), '')
    assert_equal ['lookup: argument "list" is not valid JSON'], logged
    assert_equal({'list' => '[{"a": "SECRET"]'}, JSON.parse(message.dig('tool_calls', 0, 'function', 'arguments')))

    assert_equal ['unterminated call'], log_of.('', '<function=lookup>SECRET').first
    @server.instance_variable_set(:@tool_start, 9)
    logged, message = log_of.('done', '', '</tool_call>')
    assert_equal ['stray </tool_call> in the answer'], logged
    assert_equal 'done</tool_call>', message['content']
    assert_empty log_of.('done', '', '</tool_call>', tools: []).first

    @server.instance_variable_set(:@tool_start, 0)
    logged, = log_of.('<tool_call>', 'SECRET', '</tool_call>', reasoning_effort: 'high')
    assert_equal ['stray <tool_call> in the reasoning', 'stray </tool_call> in the reasoning'], logged
  end
end
