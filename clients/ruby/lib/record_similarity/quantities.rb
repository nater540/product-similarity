require_relative "call_options"
require_relative "values"
require_relative "wire"

module RecordSimilarity
  # The `Quantities` service: comparing, converting, and reading amounts, none of which touches a record or the model,
  # so it answers while the rest of the API is not ready. Get one from {Client#quantities}, which makes its calls with
  # the deadline, metadata, and retries of the client it came from (see {Client#with}). Wherever a quantity is taken it
  # accepts a {Quantity} or a Hash with `value` and `unit`, or `min`, `max`, and `unit`.
  class Quantities
    # @param invoker [Invoker] the client's invoker
    # @param config [Configuration] the client's configuration, for `parse_batch_size`
    # @param options [CallOptions] the client's deadline, metadata, and retries, applied to every call
    def initialize(invoker, config, options = CallOptions.new)
      @invoker = invoker
      @config = config
      @options = options
    end

    # Compares two versions of a record's quantities, as `Evaluate` does for the quantities of a record.
    #
    # @example A weight that changed
    #   scores = client.quantities.compare(before: { weight: { value: 3.5, unit: "g" } },
    #                                      after: { weight: { value: 7, unit: "g" } })
    # @param before [Hash{String, Symbol => Quantity, Hash}] the earlier version's quantities, by name
    # @param after [Hash{String, Symbol => Quantity, Hash}] the later version's quantities, by name
    # @param original [Hash{String, Symbol => Quantity, Hash}] the first value each quantity ever had, which makes a
    #   name that only `after` holds restored and not added
    # @return [Array<QuantityScore>] one for each name in `before` or `after`, in order of name
    # @raise [ArgumentError] for a quantity that is neither a {Quantity} nor a valid Hash
    # @raise [InvalidArgument] for a quantity the server refuses
    # @raise [Unavailable] when the server cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def compare(before:, after:, original: {})
      request = Recordsimilarity::V1::CompareQuantitiesRequest.new(
        before: wire_map(before), after: wire_map(after), original: wire_map(original)
      )
      Wire.quantity_scores(unary(:compare, request))
    end

    # Writes a quantity in another unit. Units that do not measure the same thing are an answer (a {Conversion} with no
    # `converted`), not an error.
    #
    # @example Grams into ounces
    #   client.quantities.convert({ value: 28, unit: "g" }, to: "oz").converted
    # @param quantity [Quantity, Hash] the quantity to convert
    # @param to [String, nil] the unit to write it in, sent only when given
    # @return [Conversion] the dimensions and, when the units agree, the converted quantity
    # @raise [ArgumentError] for a quantity that is neither a {Quantity} nor a valid Hash
    # @raise [InvalidArgument] for a quantity or a blank `to` the server refuses
    # @raise [Unavailable] when the server cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def convert(quantity, to: nil)
      request = Recordsimilarity::V1::ConvertQuantityRequest.new(quantity: Wire.quantity(Quantity.coerce(quantity)))
      request.to_unit = to if to
      Wire.conversion(unary(:convert, request))
    end

    # Lists the units this server converts.
    #
    # @example
    #   client.quantities.units.map(&:base_unit).uniq
    # @return [Array<Unit>] the units
    # @raise [Unavailable] when the server cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def units
      Wire.units(unary(:list_units, Recordsimilarity::V1::ListUnitsRequest.new))
    end

    # Reads amounts written as text, such as `"3.5 g"`, each whole or refused. The texts go in calls of at most
    # `parse_batch_size`, in order, and the answers come back in the order of the texts. A call that fails raises its
    # error and the answers already read are discarded. The deadline, from the configuration or {Client#with}, applies
    # to each call.
    #
    # @example
    #   client.quantities.parse("3.5 g", "eighth").map(&:quantity)
    # @param texts [Array<String>] the texts to read; none sends nothing
    # @return [Array<ParsedAmount>] one for each text, each with its quantity or its problem
    # @raise [ArgumentError] for a text that is not a String, naming its index, before anything is sent
    # @raise [InvalidArgument] when the server refuses a call, such as for too many texts
    # @raise [Unavailable] when the server cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def parse(*texts)
      bad = texts.index { |t| !t.is_a?(String) }
      raise ArgumentError, "text #{bad} is not a String, got #{Normalize.a(texts[bad])}" if bad

      texts.each_slice(@config.parse_batch_size).flat_map do |slice|
        request = Recordsimilarity::V1::ParseAmountsRequest.new(texts: slice)
        Wire.parsed_amounts(slice, unary(:parse, request))
      end
    end

    private

    def unary(method, request) = @invoker.unary(:quantities, method, request, **@options.to_h)

    def wire_map(quantities)
      quantities.to_h { |name, value| [name.to_s, Wire.quantity(Quantity.coerce(value))] }
    end
  end
end
