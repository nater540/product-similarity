require_relative "proto"
require_relative "values"

module RecordSimilarity
  # Translates between the client's values and the generated protobuf messages.
  module Wire
    WRITE_MODES = { enforce: Recordsimilarity::V1::WriteMode::WRITE_MODE_ENFORCE,
                    dry_run: Recordsimilarity::V1::WriteMode::WRITE_MODE_DRY_RUN,
                    force: Recordsimilarity::V1::WriteMode::WRITE_MODE_FORCE }.freeze
    private_constant :WRITE_MODES

    module_function

    # @param record [Record] the record to send
    # @return [Recordsimilarity::V1::Record] the message; an absent id or brand id is left unset
    def record(record)
      wire = Recordsimilarity::V1::Record.new(fields: record.fields,
                                              quantities: record.quantities.transform_values { |q| quantity(q) })
      wire.id = record.id if record.id
      wire.brand_id = record.brand_id if record.brand_id
      wire
    end

    # @param quantity [Quantity] the quantity to send
    # @return [Recordsimilarity::V1::Quantity] the message
    def quantity(quantity)
      Recordsimilarity::V1::Quantity.new(min: quantity.min, max: quantity.max, unit: quantity.unit)
    end

    # @param original [Original] the anchor values to send
    # @return [Recordsimilarity::V1::Original] the message
    def original(original)
      Recordsimilarity::V1::Original.new(fields: original.fields,
                                         quantities: original.quantities.transform_values { |q| quantity(q) })
    end

    # @param mode [Symbol] `:enforce`, `:dry_run`, or `:force`
    # @return [Integer] the `WriteMode` enum number
    # @raise [ArgumentError] when the mode is not one of the three
    def write_mode(mode)
      WRITE_MODES.fetch(mode) do
        raise ArgumentError, "unknown write mode #{mode.inspect}; use one of :enforce, :dry_run, :force"
      end
    end
  end
end
