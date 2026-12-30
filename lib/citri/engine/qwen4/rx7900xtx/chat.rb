require_relative 'base'
require 'base64'
require 'json'
require 'securerandom'
require_relative 'sampling'

class Citri::Engine::Qwen4::RX7900XTX
  # Text turns, images and function calls in the Qwen4 GGUF chat template.
  class Chat
    IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'

    # Message text is marked in the rendered prompt with bytes that valid UTF-8
    # never contains, so that the tokens of its text are never read as the
    # template's delimiters (see Chat.tokens).
    OPEN = "\xFF".b.freeze
    CLOSE = "\xFE".b.freeze
    attr_reader :tools

    # The bytes of each image in the last prompt, in order of appearance, and
    # the number of system messages at its beginning.
    attr_reader :images, :system_turns

    # choice is an OpenAI tool_choice: "auto", "none", "required", or
    # {"type": "function", "function": {"name": ...}}, which offers only that
    # function and requires a call. The server enforces a required call by
    # making the answer open with <tool_call> (see ForcedToken).
    def initialize(messages, tools, choice)
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      name = choice.dig('function', 'name') if choice.is_a?(Hash) && choice['type'] == 'function' && choice['function'].is_a?(Hash)
      unless %w[auto none required].include?(choice) || identifier?(name)
        raise ArgumentError, 'tool_choice must be auto, none, required or a function'
      end
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      @messages = messages
      @tools = choice == 'none' ? [] : tools
      @defs = {}
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && identifier?(f['name'])
        params = f.fetch('parameters', {})
        raise ArgumentError, 'expected function parameters schema' unless params.is_a?(Hash) && params.fetch('properties',{}).is_a?(Hash)
        defs = params['$defs'] || params['definitions']
        @defs[f['name']] = defs.is_a?(Hash) ? defs : {}
        [f['name'],params.fetch('properties',{})]
      end
      if name
        raise ArgumentError, "tool_choice names an unknown function: #{name}" unless @schemas.key?(name)
        @tools = @tools.select { |tool| tool['function']['name'] == name }
        @schemas = @schemas.slice(name)
      end
      @required = choice == 'required' || !name.nil?
      raise ArgumentError, 'tool_choice requires a call but no tools were given' if @required && @tools.empty?
    end

    # Whether the request needs a function call (tool_choice).
    def required? = @required

    def prompt(sampling)
      header = "<|im_start|>system\nReasoning effort is set to #{Sampling::DEFAULT_EFFORT}."
      unless @tools.empty?
        header << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        header << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        @tools.each { |tool| header << "#{plain(Chat.tojson(tool))}\n" }
        header << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        header << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
      end
      # The system messages that it starts with, the header first.
      @system_turns = 1 + @messages.take_while { |msg| msg.is_a?(Hash) && %w[system developer].include?(msg['role']) }.size
      @images = []
      turns = @messages.map do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        content = msg['content']
        if content.is_a?(Array)
          content = content.map do |part|
            raise ArgumentError, 'expected a text or image content part' unless part.is_a?(Hash) && %w[text image_url].include?(part['type'])
            next plain(part['text']) if part['type'] == 'text'
            @images << image_bytes(part['image_url'])
            IMAGE
          end.join
        end
        content = '' if content.nil? && role == 'assistant' && msg['tool_calls'].is_a?(Array)
        unless msg['content'].is_a?(Array)
          checked(content)
          content = plain(role == 'assistant' ? content.strip : content)
        end
        if role == 'assistant'
          content = "<think>#{plain(checked(msg.fetch('reasoning_content','')).strip)}</think>#{content}"
          calls = msg.fetch('tool_calls', [])
          raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each { |call| content << render_call(call) }
        elsif role == 'tool'
          content += "\n"
        end
        "<|im_start|>#{role}\n#{content}<|im_end|>\n"
      end
      sampling.format_prompt(header + "<|im_end|>\n" + turns.join)
    end

    # The special tokens by their text, to find in one scan those that a prompt
    # has. Delimiters like <|im_end|> and <think>, without brackets inside,
    # cannot overlap. Chat.tokens still matches them with the bounds of
    # message text.
    class SpecialIndex
      # Possessive, as backtracking takes memory for each byte.
      DELIMITER = /<[^<>]++>/n

      def initialize(entries)
        @entries = entries.freeze
      end

      def candidates(text)
        found = {}
        text.scan(DELIMITER) do |key|
          entry = @entries[key]
          found[key] = entry if entry
        end
        found.values
      end
    end
    private_constant :SpecialIndex

    # Returns the list as it is if another kind of text is among them.
    def self.index_specials(specials)
      entries = {}
      specials.each do |entry|
        id, special, user_defined = entry
        key = special.b
        return specials unless id.is_a?(Integer) && /\A<[^<>]+>\z/n.match?(key) && !entries.key?(key)

        entries[key.freeze] = [id, key, user_defined].freeze
      end
      SpecialIndex.new(entries)
    end

    # The tokens of a prompt rendered by #prompt. As llama.cpp does, the text of
    # special tokens (SPECIALS, from Vocab.specials) is matched first, longest
    # first, and the text between them is tokenized as ordinary text. Within
    # message text only user-defined tokens are matched, as llama.cpp does when
    # not parsing special tokens, so that a message can mention <|im_end|>
    # without ending itself. Without such mentions, the tokens are those of the
    # unmarked prompt tokenized whole. start: the byte of the prompt to start
    # at, when the tokens before it are known.
    def self.tokens(vocab, specials, marked, start: 0)
      if start.positive?
        rest = marked.byteslice(start..)
        marked = inside_message?(marked, start) ? OPEN + rest : rest
      end
      text = +''.b
      spans = []
      position = 0
      while (open = marked.index(OPEN, position))
        close = marked.index(CLOSE, open + 1) or raise ArgumentError, 'unterminated message text'
        text << marked.byteslice(position, open - position)
        spans << [text.bytesize, text.bytesize + close - open - 1]
        text << marked.byteslice(open + 1, close - open - 1)
        position = close + 1
      end
      text << marked.byteslice(position, marked.bytesize - position)
      specials = specials.candidates(text) if specials.is_a?(SpecialIndex)
      inside = ->(from, to) do
        i = spans.bsearch_index { |_, finish| finish > from }
        i && spans[i][0] < to
      end
      pieces = [[0, text.bytesize]]
      specials.each do |id, special, user_defined|
        needle = special.b
        next if needle.empty? || !text.include?(needle)
        pieces = pieces.flat_map do |piece|
          next [piece] if piece.is_a?(Integer)
          from, to = piece
          out = []
          search = from
          while (match = text.index(needle, search)) && match + needle.bytesize <= to
            unless user_defined || !inside.(match, match + needle.bytesize)
              search = match + 1
              next
            end
            out << [from, match] if match > from
            out << id
            from = search = match + needle.bytesize
          end
          out << [from, to] if to > from
          out
        end
      end
      head, tail = tokens_around(vocab)
      head = [] if start.positive?
      head + pieces.flat_map do |piece|
        next [piece] if piece.is_a?(Integer)
        Vocab.tokens(vocab, text.byteslice(piece[0], piece[1] - piece[0]).force_encoding(Encoding::UTF_8), false, false)
      end + tail
    end

    # The tokens that the vocabulary adds before and after a text.
    def self.tokens_around(vocab)
      ids = Vocab.tokens(vocab, 'a', true, true)
      bare = Vocab.tokens(vocab, 'a', false, false)
      cut = ids.each_cons(bare.size).find_index(bare) || 0
      [ids.first(cut), ids.drop(cut + bare.size)]
    end

    # Whether the byte is in message text.
    def self.inside_message?(marked, byte)
      return false if byte.zero?
      (marked.rindex(OPEN, byte-1) || -1) > (marked.rindex(CLOSE, byte-1) || -1)
    end

    # Finds the byte of a rendered prompt where one of its tokens starts, for
    # the prompt cache. special_sizes: the bytes of the special tokens by ID.
    # known, size: a number of tokens and where the next one starts, to count
    # from; each answer takes their place. limit: the last token that it can
    # tell of (an image's first).
    class Offsets
      def initialize(vocab, specials, special_sizes, marked, ids, known: 0, size: 0, limit: nil)
        @vocab, @specials, @special_sizes, @marked, @ids = vocab, specials, special_sizes, marked, ids
        @known, @size, @limit = known, size, limit || ids.size
      end

      # Nil also where the rest of the text is not tokenized as in the whole:
      # in the middle of a character, or between "|" and ">a", say, tokens of
      # a "|>" that "a" follows, as ">a" is a token too.
      def call(n)
        return if n > @limit
        # The tokens before the text are none of its bytes.
        from, byte = n >= @known && @known.positive? ? [@known, @size] : [Chat.tokens_around(@vocab).first.size, 0]
        return if n < from
        byte = skip(from, byte, n)
        return if inside_character?(byte)
        @known, @size = n, byte
        byte if same_from?(n, byte)
      end

      private

      # The byte where token n starts, from that of an earlier one.
      def skip(from, byte, n)
        left = @ids[from...n].sum { |id| @special_sizes[id] || Vocab.piece(@vocab, id).bytesize }
        inside = Chat.inside_message?(@marked, byte)
        while (mark = @marked.index(inside ? CLOSE : OPEN, byte)) && byte+left > mark
          left -= mark-byte
          byte = mark+1
          inside = !inside
        end
        byte + left
      end

      def inside_character?(byte) = byte < @marked.bytesize && @marked.getbyte(byte) & 0xC0 == 0x80

      # Tokenizes the text of the next eight tokens alone. The end of that may
      # differ, as it is cut too; once some are the same, those after them are.
      def same_from?(n, byte)
        return true if byte.zero?
        last = [n+8, @limit].min
        stop = skip(n, byte, last)
        stop += 1 while inside_character?(stop)
        text = @marked.byteslice(0, stop)
        text << CLOSE if Chat.inside_message?(text, stop)
        same = stop == @marked.bytesize ? last-n : [last-n, 4].min
        Chat.tokens(@vocab, @specials, text, start: byte).first(same) == @ids[n, same]
      end
    end

    # Returns nil when text is not a call to an offered function. Yields what
    # is wrong with a call, without the model's text, for the server's log.
    def parse_call(text)
      problem = lambda do |message|
        yield message if block_given?
        nil
      end
      match = /\A\s*<function=([^>\n]+)>\s*(.*?)\s*<\/function>\s*\z/m.match(text)
      return problem.('malformed function block') unless match
      return problem.('unknown function') unless (properties = @schemas[match[1]])
      args = {}
      rest = match[2]
      until rest.empty?
        param = /\A<parameter=([^>\n]+)>\n?/.match(rest)
        close = param && value_end(param.post_match, properties.keys - args.keys - [param[1]])
        return problem.("#{match[1]}: malformed parameter block") unless close
        key = param[1]
        val = close.pre_match.delete_suffix("\n")
        if json_value?(properties[key], @defs.fetch(match[1], {}))
          begin
            val = JSON.parse(val)
          rescue JSON::ParserError
            # Some schemas allow either strings or other JSON values.
            problem.("#{match[1]}: argument #{key[0, 64].inspect} is not valid JSON") if val.match?(/\A\s*[\[{]/)
          end
        end
        args[key] = val
        rest = close.post_match.sub(/\A\s+/, '')
      end
      {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: match[1], arguments: JSON.generate(args)}}
    end

    private

    # An opening tag, or a closing tag with what follows it: the next
    # parameter's name (1) or the end of the call (2).
    PARAMETER_TAG = %r{<parameter=[^>\n]+>|</parameter>(?=\s*(?:<parameter=([^>\n]+)>|(\z))|)}
    private_constant :PARAMETER_TAG

    # The match of the closing tag that ends a parameter's value, or nil. The
    # model doesn't escape values, so a value may itself contain these tags,
    # e.g. a file about tool calls. The value ends at a closing tag followed by
    # another parameter or the end of the call, outside any pair of tags in the
    # value. If the value's own tags don't pair up, it ends at the first such
    # tag that leads to one of the unset parameters or the end, unless that
    # parameter appears twice: then the call is ambiguous.
    def value_end(text, unset)
      depth = 0
      ends = []
      text.scan(PARAMETER_TAG) do
        tag = Regexp.last_match
        if tag[0] != '</parameter>'
          depth += 1
          next
        end
        return tag if depth.zero? && (tag[1] || tag[2])
        ends << tag if tag[2] || unset.include?(tag[1])
        depth -= 1 if depth.positive?
      end
      ends.first if ends.count { |tag| tag[1] == ends.first[1] } == 1
    end

    def identifier?(s) = s.is_a?(String) && !s.empty? && !s.match?(/[<>\r\n]/)

    # Whether a parameter's value is read as JSON rather than kept as text: a
    # type other than string, or a $ref (local definitions resolved) or
    # anyOf/oneOf/allOf branch that has one. Pydantic writes nested models as
    # {"$ref": "#/$defs/Model"}, which clients then validate as objects.
    # A schema without any type stays text, as before.
    def json_value?(schema, defs, depth = 0)
      return false unless schema.is_a?(Hash) && depth < 16
      if (ref = schema['$ref']).is_a?(String)
        name = ref[%r{\A#/(?:\$defs|definitions)/([^/]+)\z}, 1]
        return name ? json_value?(defs[name], defs, depth + 1) : true
      end
      return schema['type'] != 'string' if schema['type']
      %w[anyOf oneOf allOf].any? do |k|
        schema[k].is_a?(Array) && schema[k].any? { |s| json_value?(s, defs, depth + 1) }
      end
    end

    def checked(text)
      raise ArgumentError, 'expected text message content' unless text.is_a?(String)
      text
    end

    # Text from a message, marked for Chat.tokens.
    def plain(text)
      text = checked(text).dup.force_encoding(Encoding::UTF_8)
      text = text.scrub unless text.valid_encoding?
      text.empty? ? text.b : OPEN + text.b + CLOSE
    end

    # Images arrive inline as data URLs: the server fetches nothing.
    def image_bytes(image)
      url = image.is_a?(Hash) ? image['url'] : image
      match = %r{\Adata:image/[\w.+-]+;base64,(.*)\z}m.match(url.to_s)
      raise ArgumentError, 'expected an image as a base64 data URL' unless match
      Base64.decode64(match[1])
    end

    def render_call(call)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{plain(f['name'])}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{plain(key)}>\n#{plain(checked(value.is_a?(String) ? value : Chat.tojson(value)))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end

    # The GGUF template's tojson filter as llama.cpp and Hugging Face render
    # it, i.e. Python's json.dumps: ", " and ": " separators, non-ASCII kept.
    # The model saw tool schemas spaced this way in training; compact JSON
    # measurably weakens tool calling with reasoning off.
    def self.tojson(value)
      case value
      when Hash then '{' + value.map { |k, v| "#{JSON.generate(k.to_s)}: #{tojson(v)}" }.join(', ') + '}'
      when Array then '[' + value.map { |v| tojson(v) }.join(', ') + ']'
      else JSON.generate(value)
      end
    end
  end
end
