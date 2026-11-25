module RecordSimilarity
  # Checks and normalizes what a caller hands over, by Ruby type only; every rule of judging stays with the server.
  module Normalize
    module_function

    # Names a refused value by its class, so that a message never carries a record's text or brand.
    #
    # @param value [Object] the refused value
    # @return [String] its class with an article, such as `an Array`
    def a(value)
      name = value.class.name
      "#{name.match?(/\A[AEIOU]/) ? 'an' : 'a'} #{name}"
    end

    # @param value [Object] an amount
    # @return [Float] the amount as a `Float`
    # @raise [ArgumentError] when it is not an `Integer`, `Float`, `Rational`, or other `Numeric` that converts
    def amount(value)
      raise ArgumentError, "a quantity amount must be a number, got #{a(value)}" unless value.is_a?(Numeric)

      value.to_f
    end

    # @param name [String] the setting's name, for the message
    # @param value [Object] the value to check
    # @return [String, nil] the value
    # @raise [ArgumentError] when it is neither `nil` nor a `String`
    def optional_string(name, value)
      return value if value.nil? || value.is_a?(String)

      raise ArgumentError, "#{name} must be nil or a String, got #{a(value)}"
    end

    # @param fields [Hash{String, Symbol => String, nil}] text fields by name
    # @return [Hash{String => String}] the fields with string keys and no `nil` values, frozen
    # @raise [ArgumentError] when a value is not a string
    def fields(fields)
      fields.each_with_object({}) do |(name, value), out|
        next if value.nil?
        raise ArgumentError, "field `#{name}` must be a String, got #{a(value)}" unless value.is_a?(String)

        out[name.to_s] = value
      end.freeze
    end

    # @param quantities [Hash{String, Symbol => Quantity, Hash, nil}] quantities by name
    # @return [Hash{String => Quantity}] the quantities coerced, with string keys and no `nil` values, frozen
    # @raise [ArgumentError] when a quantity is refused by {Quantity.coerce}
    def quantities(quantities)
      quantities.each_with_object({}) do |(name, value), out|
        out[name.to_s] = Quantity.coerce(value) unless value.nil?
      end.freeze
    end
  end

  # An amount with a unit: one value (`min` equals `max`) or a range.
  #
  # @!attribute [r] min
  #   @return [Float] the lower bound
  # @!attribute [r] max
  #   @return [Float] the upper bound
  # @!attribute [r] unit
  #   @return [String] the unit as written; whether it is known is the server's to say
  Quantity = Data.define(:min, :max, :unit) do
    # @param min [Numeric] the lower bound
    # @param max [Numeric] the upper bound
    # @param unit [String] the unit
    # @raise [ArgumentError] when an amount is not a number or the unit is not a string
    def initialize(min:, max:, unit:)
      raise ArgumentError, "a quantity unit must be a String, got #{Normalize.a(unit)}" unless unit.is_a?(String)

      super(min: Normalize.amount(min), max: Normalize.amount(max), unit:)
    end

    # @param value [Numeric] the amount
    # @param unit [String] the unit
    # @return [Quantity] a quantity whose `min` and `max` are `value`
    # @raise [ArgumentError] when an amount is not a number or the unit is not a string
    def self.single(value, unit) = new(min: value, max: value, unit:)

    # @param min [Numeric] the lower bound
    # @param max [Numeric] the upper bound
    # @param unit [String] the unit
    # @return [Quantity] the range; `min` above `max` is left for the server to judge
    # @raise [ArgumentError] when an amount is not a number or the unit is not a string
    def self.range(min, max, unit) = new(min:, max:, unit:)

    # Reads a quantity from a {Quantity} or from a hash in either form of the export file, `value` and `unit`, or `min`,
    # `max` and `unit`, with string or symbol keys.
    #
    # @param value [Quantity, Hash] what to read
    # @return [Quantity] the quantity
    # @raise [ArgumentError] when it is neither, the hash is of any other shape, or an amount or unit is refused
    def self.coerce(value)
      return value if value.is_a?(Quantity)
      raise ArgumentError, "a quantity must be a Quantity or a Hash, got #{Normalize.a(value)}" unless value.is_a?(Hash)

      hash = value.transform_keys(&:to_s)
      return single(hash["value"], hash["unit"]) if shape?(hash, %w[value unit])
      return range(hash["min"], hash["max"], hash["unit"]) if shape?(hash, %w[min max unit])

      raise ArgumentError, "a quantity hash needs `value` and `unit`, or `min`, `max` and `unit`; got #{hash.keys}"
    end

    # @param hash [Hash{String => Object}] a quantity hash
    # @param keys [Array<String>] the keys one form must have
    # @return [Boolean] whether the hash has exactly those keys
    # @raise [ArgumentError] when the hash mixes the two forms or carries a key neither form has
    def self.shape?(hash, keys)
      unknown = hash.keys - %w[value min max unit]
      raise ArgumentError, "a quantity hash has an unknown key `#{unknown.first}`" unless unknown.empty?
      if hash.key?("value") && (hash.key?("min") || hash.key?("max"))
        raise ArgumentError, "a quantity hash gives `value` and `min` or `max` together"
      end

      hash.keys.sort == keys.sort
    end
    private_class_method :shape?

    # @return [Boolean] whether `min` equals `max`
    def single? = min == max
  end

  # A record as the server judges it.
  #
  # @!attribute [r] id
  #   @return [String, nil] the record's id, or `nil` for one the server need not keep
  # @!attribute [r] brand_id
  #   @return [String, nil] the key of the brand that owns the record
  # @!attribute [r] fields
  #   @return [Hash{String => String}] the text fields, frozen
  # @!attribute [r] quantities
  #   @return [Hash{String => Quantity}] the quantities, frozen
  Record = Data.define(:id, :brand_id, :fields, :quantities) do
    # @param id [String, nil] the record's id
    # @param brand_id [String, nil] the brand's key
    # @param fields [Hash{String, Symbol => String, nil}] text fields; `nil` values are left out
    # @param quantities [Hash{String, Symbol => Quantity, Hash, nil}] quantities; `nil` values are left out
    # @raise [ArgumentError] when an id is not a string, a field value is not a string, or a quantity is refused
    def initialize(id: nil, brand_id: nil, fields: {}, quantities: {})
      super(id: Normalize.optional_string("id", id), brand_id: Normalize.optional_string("brand_id", brand_id),
            fields: Normalize.fields(fields), quantities: Normalize.quantities(quantities))
    end
  end

  # The values a record's fields and quantities were first stored with, for an import to give as its anchor.
  #
  # @!attribute [r] fields
  #   @return [Hash{String => String}] the text fields, frozen
  # @!attribute [r] quantities
  #   @return [Hash{String => Quantity}] the quantities, frozen
  Original = Data.define(:fields, :quantities) do
    # @param fields [Hash{String, Symbol => String, nil}] text fields; `nil` values are left out
    # @param quantities [Hash{String, Symbol => Quantity, Hash, nil}] quantities; `nil` values are left out
    # @raise [ArgumentError] when a field value is not a string or a quantity is refused
    def initialize(fields: {}, quantities: {})
      super(fields: Normalize.fields(fields), quantities: Normalize.quantities(quantities))
    end
  end

  # One line of an import.
  #
  # @!attribute [r] record
  #   @return [Record] the record to create
  # @!attribute [r] anchor
  #   @return [Original, nil] the anchor to store with it, or `nil` for the record itself
  ImportRecord = Data.define(:record, :anchor) do
    # @param record [Record] the record to create
    # @param anchor [Original, nil] the anchor to store with it
    # @raise [ArgumentError] when the record is not a {Record}, or the anchor is neither `nil` nor an {Original}
    def initialize(record:, anchor: nil)
      raise ArgumentError, "record: must be a Record, got #{Normalize.a(record)}" unless record.is_a?(Record)
      unless anchor.nil? || anchor.is_a?(Original)
        raise ArgumentError, "anchor: must be nil or an Original, got #{Normalize.a(anchor)}"
      end

      super
    end
  end
end
