require_relative "values"

module RecordSimilarity
  # How one field of a record compares with its baseline.
  #
  # @!attribute [r] field
  #   @return [String] the field's name
  # @!attribute [r] change
  #   @return [Symbol] `:unchanged`, `:modified`, `:added`, `:removed`, `:restored`, `:unspecified`, or `:unknown`
  # @!attribute [r] change_value
  #   @return [Integer] the number the server sent for `change`, which is the only trace of an unknown one
  # @!attribute [r] similarity
  #   @return [Float, nil] the cosine similarity of the two texts, or `nil` for an added or removed field
  # @!attribute [r] weight
  #   @return [Float] the field's weight in the overall score
  # @!attribute [r] below_floor
  #   @return [Boolean] whether the similarity is below the field's own floor, which rejects the record
  FieldScore = Data.define(:field, :change, :change_value, :similarity, :weight, :below_floor)

  # How one quantity of a record compares with its baseline.
  #
  # @!attribute [r] field
  #   @return [String] the quantity's name
  # @!attribute [r] change
  #   @return [Symbol] `:unchanged`, `:modified`, `:added`, `:removed`, `:restored`, `:incomparable`, `:unspecified`,
  #     or `:unknown`
  # @!attribute [r] change_value
  #   @return [Integer] the number the server sent for `change`
  # @!attribute [r] factor
  #   @return [Float, nil] how many times larger or smaller the amount became (at least 1), or `nil` when no number
  #     describes the change
  # @!attribute [r] zero_crossing
  #   @return [Boolean] whether the amount moved between zero and a value above zero
  # @!attribute [r] incomparable
  #   @return [Boolean] whether the two values are in units that cannot be converted into one another
  # @!attribute [r] previous_unit
  #   @return [String, nil] the unit of the value compared with, or `nil` for an added quantity
  # @!attribute [r] unit
  #   @return [String, nil] the record's unit, or `nil` for a removed quantity
  # @!attribute [r] beyond_limit
  #   @return [Boolean] whether the quantity exceeds a limit the server's schema sets for it
  QuantityScore = Data.define(:field, :change, :change_value, :factor, :zero_crossing, :incomparable, :previous_unit,
                              :unit, :beyond_limit)

  # One reason a revision was rejected, as data.
  #
  # @!attribute [r] code
  #   @return [Symbol] `:below_threshold`, `:field_below_floor`, `:anchor_drift`, `:quantity_beyond_factor`,
  #     `:quantity_incomparable`, `:measure_changed`, or `:unknown` for a code this client does not know, and for a
  #     reason a server older than `reason_details` sent as a sentence only
  # @!attribute [r] code_value
  #   @return [Integer, nil] the number the server sent for `code`, or `nil` when it sent none
  # @!attribute [r] message
  #   @return [String] the server's sentence for the reason, which is for people and may change
  # @!attribute [r] subject
  #   @return [String, nil] the field or quantity the reason is about, or `nil` for a reason about the whole record
  # @!attribute [r] value
  #   @return [Float, nil] what was measured (a similarity, or a factor), or `nil` when no number describes it
  # @!attribute [r] limit
  #   @return [Float, nil] the limit the value was held to, or `nil` for a yes-or-no rule
  Reason = Data.define(:code, :code_value, :message, :subject, :value, :limit)

  # What `Evaluate` decided about a record.
  #
  # @!attribute [r] verdict
  #   @return [Symbol] `:embedded`, `:created`, `:accepted`, `:rejected`, `:unspecified`, or `:unknown`
  # @!attribute [r] verdict_value
  #   @return [Integer] the number the server sent for `verdict`
  # @!attribute [r] similarity
  #   @return [Float, nil] the weighted mean similarity to the baseline, or `nil` when there was no baseline
  # @!attribute [r] threshold
  #   @return [Float] the overall threshold that applied
  # @!attribute [r] fields
  #   @return [Array<FieldScore>] the per-field detail, empty when there was no baseline
  # @!attribute [r] anchor_similarity
  #   @return [Float, nil] the weighted mean similarity to the record's anchor, or `nil` when it was not measured
  # @!attribute [r] stored
  #   @return [Boolean] whether the call changed what is stored
  # @!attribute [r] reasons
  #   @return [Array<Reason>] why a rejected record was rejected, in the server's order; empty otherwise
  # @!attribute [r] vector
  #   @return [Array<Float>] the record's composite vector, empty unless it was asked for
  # @!attribute [r] revision
  #   @return [Integer] how many times the record has been written, zero if never
  # @!attribute [r] quantities
  #   @return [Array<QuantityScore>] the per-quantity detail, empty when there was no baseline
  # @!attribute [r] measure_changed
  #   @return [Boolean] whether the record changed which measures it is described by
  Evaluation = Data.define(:verdict, :verdict_value, :similarity, :threshold, :fields, :anchor_similarity, :stored,
                           :reasons, :vector, :revision, :quantities, :measure_changed) do
    # @return [Boolean] whether the record is similar enough to its baseline to be the same record
    def accepted? = verdict == :accepted

    # @return [Boolean] whether the record differs too much from its baseline
    def rejected? = verdict == :rejected

    # @return [Boolean] whether the record had no baseline and is now its own
    def created? = verdict == :created

    # @return [Boolean] whether the record had no id, so it was embedded and nothing was compared or stored
    def embedded? = verdict == :embedded

    # @return [Boolean] whether the call changed what is stored
    def stored? = stored

    # @param name [String, Symbol] a field's name
    # @return [FieldScore, nil] the field's score, or `nil` when neither side had the field
    def field(name) = fields.find { |score| score.field == name.to_s }

    # @param name [String, Symbol] a quantity's name
    # @return [QuantityScore, nil] the quantity's score, or `nil` when neither side had the quantity
    def quantity(name) = quantities.find { |score| score.field == name.to_s }
  end

  # One record `FindSimilar` found.
  #
  # @!attribute [r] id
  #   @return [String] the record's id
  # @!attribute [r] brand_id
  #   @return [String, nil] the key of the brand that owns the record
  # @!attribute [r] similarity
  #   @return [Float] the cosine similarity to the query
  Neighbor = Data.define(:id, :brand_id, :similarity)

  # One stored record a menu item was scored against.
  #
  # @!attribute [r] id
  #   @return [String] the record's id
  # @!attribute [r] brand_id
  #   @return [String, nil] the key of the brand that owns the record
  # @!attribute [r] similarity
  #   @return [Float] the weighted mean of the per-field similarities over the fields both sides have, which the
  #     decision is made on
  # @!attribute [r] search_similarity
  #   @return [Float] the score the search found the candidate by, which `FindSimilar` would report for it
  # @!attribute [r] fields
  #   @return [Array<FieldScore>] the per-field detail, with the stored record as the baseline
  # @!attribute [r] quantities
  #   @return [Array<QuantityScore>] the per-quantity detail, read the same way
  MatchCandidate = Data.define(:id, :brand_id, :similarity, :search_similarity, :fields, :quantities)

  # What `Match` found for a menu item.
  #
  # @!attribute [r] candidates
  #   @return [Array<MatchCandidate>] the candidates, best first
  # @!attribute [r] decision
  #   @return [Symbol] `:not_judged`, `:matched`, `:no_match`, `:unspecified`, or `:unknown`
  # @!attribute [r] decision_value
  #   @return [Integer] the number the server sent for `decision`
  # @!attribute [r] threshold
  #   @return [Float, nil] the threshold the best candidate was held to, or `nil` when there was none
  MatchResult = Data.define(:candidates, :decision, :decision_value, :threshold) do
    # @return [Boolean] whether the best candidate is at or above the threshold
    def matched? = decision == :matched
  end

  # What an import did with one record of its stream.
  #
  # @!attribute [r] index
  #   @return [Integer] which record of the stream this answers, counting from 0
  # @!attribute [r] id
  #   @return [String, nil] the record's id as it was sent, or `nil` when it had none
  # @!attribute [r] outcome
  #   @return [Symbol] `:created`, `:exists`, `:failed`, `:unspecified`, or `:unknown`
  # @!attribute [r] outcome_value
  #   @return [Integer] the number the server sent for `outcome`
  # @!attribute [r] status
  #   @return [Symbol, nil] for a failed record, the gRPC status the same record would have got from `Evaluate`
  #     (such as `:invalid_argument`); `nil` for the others
  # @!attribute [r] message
  #   @return [String] for a failed record, what was wrong; empty otherwise
  ImportResult = Data.define(:index, :id, :outcome, :outcome_value, :status, :message) do
    # @return [Boolean] whether the record is now stored at revision 1
    def created? = outcome == :created

    # @return [Boolean] whether a record was already stored under the id and was left as it was
    def exists? = outcome == :exists

    # @return [Boolean] whether the record was not stored
    def failed? = outcome == :failed
  end

  # One field of the server's schema.
  #
  # @!attribute [r] name
  #   @return [String] the field's name
  # @!attribute [r] weight
  #   @return [Float] the field's weight in the overall score
  # @!attribute [r] required
  #   @return [Boolean] whether a record must have the field
  # @!attribute [r] reject_below
  #   @return [Float, nil] the field's floor, or `nil` when it has none
  FieldDescription = Data.define(:name, :weight, :required, :reject_below)

  # One quantity of the server's schema.
  #
  # @!attribute [r] name
  #   @return [String] the quantity's name
  # @!attribute [r] reject_above_factor
  #   @return [Float, nil] the factor beyond which a change is rejected, or `nil` when it is only reported
  # @!attribute [r] reject_incomparable
  #   @return [Boolean] whether a unit that cannot be compared with the old one is rejected
  QuantityDescription = Data.define(:name, :reject_above_factor, :reject_incomparable)

  # The rules a server judges by.
  #
  # @!attribute [r] model_fingerprint
  #   @return [String] what identifies the model, tokenizer, vector width, and truncation limit
  # @!attribute [r] dimension
  #   @return [Integer] the width of one field's vector
  # @!attribute [r] composite_dimension
  #   @return [Integer] the width of a record's composite vector
  # @!attribute [r] fields
  #   @return [Array<FieldDescription>] the schema's fields
  # @!attribute [r] threshold
  #   @return [Float] the default overall similarity threshold
  # @!attribute [r] anchor_threshold
  #   @return [Float, nil] the drift threshold against the anchor, or `nil` when drift is not enforced
  # @!attribute [r] quantities
  #   @return [Array<QuantityDescription>] the schema's quantities
  # @!attribute [r] reject_on_measure_change
  #   @return [Boolean] whether a record whose measures changed is rejected
  # @!attribute [r] match_threshold
  #   @return [Float, nil] the threshold `Match` holds its best candidate to, or `nil` when none is configured
  # @!attribute [r] match_overfetch
  #   @return [Integer] how many candidates `Match` fetches for each one it returns
  # @!attribute [r] judging_digest
  #   @return [String] sixteen hexadecimal digits that two servers share only when they judge by the same rules
  Description = Data.define(:model_fingerprint, :dimension, :composite_dimension, :fields, :threshold,
                            :anchor_threshold, :quantities, :reject_on_measure_change, :match_threshold,
                            :match_overfetch, :judging_digest)

  # A quantity converted into another unit.
  #
  # @!attribute [r] dimension
  #   @return [Symbol] what the quantity's own unit measures: `:mass`, `:volume`, `:fraction`, `:other`,
  #     `:unspecified`, or `:unknown`
  # @!attribute [r] to_dimension
  #   @return [Symbol] what the unit asked for measures, from the same names
  # @!attribute [r] converted
  #   @return [Quantity, nil] the same amount in the unit asked for, or `nil` when the two units measure different
  #     things
  Conversion = Data.define(:dimension, :to_dimension, :converted) do
    # @return [Boolean] whether the units measure the same thing, so that there is a converted amount
    def converted? = !converted.nil?
  end

  # A unit the server converts.
  #
  # @!attribute [r] spellings
  #   @return [Array<String>] every spelling the unit is recognized under, in lower case with single spaces
  # @!attribute [r] dimension
  #   @return [Symbol] what the unit measures: `:mass`, `:volume`, `:fraction`, `:unspecified`, or `:unknown`
  # @!attribute [r] base_unit
  #   @return [String] the unit its dimension is compared in
  # @!attribute [r] factor
  #   @return [Float] how many of `base_unit` one of this unit is
  Unit = Data.define(:spellings, :dimension, :base_unit, :factor)

  # What one text was read as.
  #
  # @!attribute [r] text
  #   @return [String] the text that was sent
  # @!attribute [r] quantity
  #   @return [Quantity, nil] the amount, as the text wrote it, or `nil` when the text is not an amount
  # @!attribute [r] problem
  #   @return [Symbol] why the text is not an amount (such as `:no_unit`), or `:unspecified` when it is one
  # @!attribute [r] problem_value
  #   @return [Integer] the number the server sent for `problem`
  # @!attribute [r] dimension
  #   @return [Symbol] what the amount's unit measures, `:other` for a unit the server does not convert, and
  #     `:unspecified` when the text is not an amount
  # @!attribute [r] normalized
  #   @return [Quantity, nil] the same amount in the unit its dimension is compared in, or `nil` when the text is not
  #     an amount
  ParsedAmount = Data.define(:text, :quantity, :problem, :problem_value, :dimension, :normalized) do
    # @return [Boolean] whether the text is an amount
    def amount? = !quantity.nil?
  end
end
