require_relative "proto"
require_relative "values"
require_relative "errors"
require_relative "results"

module RecordSimilarity
  # Translates between the client's values and the generated protobuf messages.
  module Wire
    WRITE_MODES = { enforce: Recordsimilarity::V1::WriteMode::WRITE_MODE_ENFORCE,
                    dry_run: Recordsimilarity::V1::WriteMode::WRITE_MODE_DRY_RUN,
                    force: Recordsimilarity::V1::WriteMode::WRITE_MODE_FORCE }.freeze
    ENUMS = { "VERDICT_" => Recordsimilarity::V1::Verdict, "FIELD_CHANGE_" => Recordsimilarity::V1::FieldChange,
              "QUANTITY_CHANGE_" => Recordsimilarity::V1::QuantityChange,
              "REASON_CODE_" => Recordsimilarity::V1::ReasonCode,
              "IMPORT_OUTCOME_" => Recordsimilarity::V1::ImportOutcome,
              "MATCH_DECISION_" => Recordsimilarity::V1::MatchDecision,
              "DIMENSION_" => Recordsimilarity::V1::Dimension,
              "AMOUNT_PROBLEM_" => Recordsimilarity::V1::AmountProblem }.freeze
    private_constant :WRITE_MODES, :ENUMS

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

    # Reads an enum the generated code returned: a known value as a symbol, an unknown one as an `Integer`.
    #
    # @param value [Symbol, Integer] the generated code's value
    # @param prefix [String] the enum's prefix in the proto, such as `"VERDICT_"`
    # @return [Array(Symbol, Integer)] the lower-case name without the prefix (`:unknown` for an unknown value) and
    #   the number
    def enum(value, prefix)
      return [:unknown, value] if value.is_a?(Integer)

      [value.to_s.delete_prefix(prefix).downcase.to_sym, ENUMS.fetch(prefix).resolve(value)]
    end

    # @param msg [Recordsimilarity::V1::EvaluateResponse] the response
    # @return [Evaluation] the response as a value
    def evaluation(msg)
      verdict, verdict_value = enum(msg.verdict, "VERDICT_")
      Evaluation.new(verdict:, verdict_value:, similarity: optional(msg, :similarity), threshold: msg.threshold,
                     fields: field_scores(msg.fields), anchor_similarity: optional(msg, :anchor_similarity),
                     stored: msg.stored, reasons: reasons(msg), vector: msg.vector.to_a.freeze, revision: msg.revision,
                     quantities: quantity_scores(msg), measure_changed: msg.measure_changed)
    end

    # @param msg [Recordsimilarity::V1::FindSimilarResponse] the response
    # @return [Array<Neighbor>] the neighbors, in the server's order
    def neighbors(msg)
      msg.neighbors.map do |n|
        Neighbor.new(id: n.id, brand_id: optional(n, :brand_id), similarity: n.similarity)
      end.freeze
    end

    # @param msg [Recordsimilarity::V1::MatchResponse] the response
    # @return [MatchResult] the response as a value
    def match_result(msg)
      decision, decision_value = enum(msg.decision, "MATCH_DECISION_")
      candidates = msg.candidates.map { |c| match_candidate(c) }.freeze
      MatchResult.new(candidates:, decision:, decision_value:, threshold: optional(msg, :threshold))
    end

    # @param msg [Recordsimilarity::V1::ImportResponse] the response
    # @return [ImportResult] the response as a value
    def import_result(msg)
      outcome, outcome_value = enum(msg.outcome, "IMPORT_OUTCOME_")
      status = Errors.code_symbol(msg.status_code) if outcome == :failed
      ImportResult.new(index: msg.index, id: optional(msg, :id), outcome:, outcome_value:, status:,
                       message: msg.message)
    end

    # @param msg [Recordsimilarity::V1::DescribeResponse] the response
    # @return [Description] the response as a value
    def description(msg)
      Description.new(
        model_fingerprint: msg.model_fingerprint, dimension: msg.dimension,
        composite_dimension: msg.composite_dimension,
        fields: msg.fields.map { |f| field_description(f) }.freeze, threshold: msg.threshold,
        anchor_threshold: optional(msg, :anchor_threshold),
        quantities: msg.quantities.map { |q| quantity_description(q) }.freeze,
        reject_on_measure_change: msg.reject_on_measure_change, match_threshold: optional(msg, :match_threshold),
        match_overfetch: msg.match_overfetch, judging_digest: msg.judging_digest
      )
    end

    # @param msg [#quantities] a response with repeated `QuantityScore`s, such as an `EvaluateResponse` or a
    #   `CompareQuantitiesResponse`
    # @return [Array<QuantityScore>] the scores, in the server's order
    def quantity_scores(msg)
      msg.quantities.map do |q|
        change, change_value = enum(q.change, "QUANTITY_CHANGE_")
        QuantityScore.new(field: q.field, change:, change_value:, factor: optional(q, :factor),
                          zero_crossing: q.zero_crossing, incomparable: q.incomparable,
                          previous_unit: optional(q, :previous_unit), unit: optional(q, :unit),
                          beyond_limit: q.beyond_limit)
      end.freeze
    end

    # @param msg [Recordsimilarity::V1::ConvertQuantityResponse] the response
    # @return [Conversion] the response as a value
    def conversion(msg)
      Conversion.new(dimension: enum(msg.dimension, "DIMENSION_").first,
                     to_dimension: enum(msg.to_dimension, "DIMENSION_").first,
                     converted: optional_quantity(msg, :converted))
    end

    # @param msg [Recordsimilarity::V1::ListUnitsResponse] the response
    # @return [Array<Unit>] the units the server converts
    def units(msg)
      msg.units.map do |u|
        Unit.new(spellings: u.spellings.to_a.freeze, dimension: enum(u.dimension, "DIMENSION_").first,
                 base_unit: u.base_unit, factor: u.factor)
      end.freeze
    end

    # @param texts [Array<String>] the texts that were sent
    # @param msg [Recordsimilarity::V1::ParseAmountsResponse] the response, one amount for each text, in order
    # @return [Array<ParsedAmount>] each text with what it was read as
    def parsed_amounts(texts, msg)
      texts.zip(msg.amounts.to_a).map do |text, a|
        problem, problem_value = enum(a.problem, "AMOUNT_PROBLEM_")
        ParsedAmount.new(text:, quantity: optional_quantity(a, :quantity), problem:, problem_value:,
                         dimension: enum(a.dimension, "DIMENSION_").first,
                         normalized: optional_quantity(a, :normalized))
      end.freeze
    end

    # @param msg [Google::Protobuf::MessageExts] a message
    # @param name [Symbol] the name of one of its optional fields
    # @return [Object, nil] the field's value, or `nil` when the sender left it out (a zero that was sent stays zero)
    def optional(msg, name) = msg.public_send(:"has_#{name}?") ? msg.public_send(name) : nil

    # @param msg [Google::Protobuf::MessageExts] a message
    # @param name [Symbol] the name of one of its optional `Quantity` fields
    # @return [Quantity, nil] the quantity, or `nil` when absent
    def optional_quantity(msg, name)
      return nil unless msg.public_send(:"has_#{name}?")

      q = msg.public_send(name)
      Quantity.range(q.min, q.max, q.unit)
    end

    # @param list [Google::Protobuf::RepeatedField<Recordsimilarity::V1::FieldScore>] the scores
    # @return [Array<FieldScore>] the scores as values
    def field_scores(list)
      list.map do |f|
        change, change_value = enum(f.change, "FIELD_CHANGE_")
        FieldScore.new(field: f.field, change:, change_value:, similarity: optional(f, :similarity),
                       weight: f.weight, below_floor: f.below_floor)
      end.freeze
    end

    # @param msg [Recordsimilarity::V1::EvaluateResponse] the response
    # @return [Array<Reason>] one reason for each sentence, with its detail when the server sent one
    def reasons(msg)
      msg.reasons.each_with_index.map do |message, i|
        detail = msg.reason_details[i]
        next Reason.new(code: :unknown, code_value: nil, message:, subject: nil, value: nil, limit: nil) unless detail

        code, code_value = enum(detail.code, "REASON_CODE_")
        Reason.new(code:, code_value:, message:, subject: optional(detail, :subject), value: optional(detail, :value),
                   limit: optional(detail, :limit))
      end.freeze
    end

    # @param msg [Recordsimilarity::V1::MatchCandidate] a candidate
    # @return [MatchCandidate] the candidate as a value
    def match_candidate(msg)
      MatchCandidate.new(id: msg.id, brand_id: optional(msg, :brand_id), similarity: msg.similarity,
                         search_similarity: msg.search_similarity, fields: field_scores(msg.fields),
                         quantities: quantity_scores(msg))
    end

    # @param msg [Recordsimilarity::V1::FieldDescription] a field of the schema
    # @return [FieldDescription] the field as a value
    def field_description(msg)
      FieldDescription.new(name: msg.name, weight: msg.weight, required: msg.required,
                           reject_below: optional(msg, :reject_below))
    end

    # @param msg [Recordsimilarity::V1::QuantityDescription] a quantity of the schema
    # @return [QuantityDescription] the quantity as a value
    def quantity_description(msg)
      QuantityDescription.new(name: msg.name, reject_above_factor: optional(msg, :reject_above_factor),
                              reject_incomparable: msg.reject_incomparable)
    end
  end
end
