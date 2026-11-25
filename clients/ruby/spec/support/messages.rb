# Builders for the protobuf messages the specs decode and the fake server answers with.
module Messages
  V1 = Recordsimilarity::V1

  # @param similarity [Float] the overall similarity
  # @return [Recordsimilarity::V1::EvaluateResponse] an accepted verdict with one unchanged field
  def accepted_pb(similarity: 0.97, **overrides)
    V1::EvaluateResponse.new(
      verdict: :VERDICT_ACCEPTED, similarity:, threshold: 0.9, stored: true, revision: 2,
      fields: [V1::FieldScore.new(field: "name", change: :FIELD_CHANGE_UNCHANGED, similarity: 1.0, weight: 1.0)],
      **overrides
    )
  end

  # Builds a rejection. `reason_details` is left out when `codes` and `raw_codes` are both `nil`.
  #
  # @param codes [Array<Symbol>, nil] known reason codes, as the generated code names them
  # @param raw_codes [Array<Integer>, nil] reason code numbers, known or not
  # @param subjects [Array<String, nil>] the subject of each reason, by index
  # @param messages [Array<String>, nil] the sentence of each reason; defaults to one per code
  # @return [Recordsimilarity::V1::EvaluateResponse] a rejected verdict
  def pb_rejection(codes: nil, raw_codes: nil, subjects: [], messages: nil)
    list = codes || raw_codes || []
    details = list.each_with_index.map do |code, i|
      V1::ReasonDetail.new(code:, subject: subjects[i], value: 0.5, limit: 0.9)
    end
    V1::EvaluateResponse.new(verdict: :VERDICT_REJECTED, similarity: 0.5, threshold: 0.9,
                             reasons: messages || Array.new(list.size) { |i| "reason #{i}" },
                             reason_details: details)
  end

  # @return [Recordsimilarity::V1::DescribeResponse] a description of a small schema
  def description_pb(**overrides)
    V1::DescribeResponse.new(
      model_fingerprint: "fp", dimension: 4, composite_dimension: 8, threshold: 0.9, anchor_threshold: 0.75,
      match_overfetch: 3, judging_digest: "0123456789abcdef",
      fields: [V1::FieldDescription.new(name: "name", weight: 2.0, required: true, reject_below: 0.5),
               V1::FieldDescription.new(name: "brand", weight: 1.0)],
      quantities: [V1::QuantityDescription.new(name: "weight", reject_above_factor: 2.0, reject_incomparable: true)],
      **overrides
    )
  end

  # @return [Recordsimilarity::V1::DescribeRequest] the request `Describe` takes
  def describe_request = V1::DescribeRequest.new
end

RSpec.configure { |config| config.include Messages }
