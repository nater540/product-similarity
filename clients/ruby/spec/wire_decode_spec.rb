RSpec.describe RecordSimilarity::Wire do
  let(:v1) { Recordsimilarity::V1 }

  it "decodes a rejection with its reasons as data, in the server's order" do
    evaluation = described_class.evaluation(pb_rejection(codes: %i[REASON_CODE_BELOW_THRESHOLD
                                                                   REASON_CODE_FIELD_BELOW_FLOOR],
                                                         subjects: [nil, "name"]))
    expect(evaluation).to be_rejected
    expect(evaluation.reasons.map(&:code)).to eq(%i[below_threshold field_below_floor])
    expect(evaluation.reasons.last.subject).to eq("name")
    expect(evaluation.reasons.first.subject).to be_nil
    expect(evaluation.reasons.map(&:message)).to eq(["reason 0", "reason 1"])
  end

  it "keeps a reason code it does not know as unknown, with its number and its sentence" do
    reason = described_class.evaluation(pb_rejection(raw_codes: [99], messages: ["a new rule"])).reasons.first
    expect([reason.code, reason.code_value, reason.message]).to eq([:unknown, 99, "a new rule"])
  end

  it "reads a rejection from a server older than reason_details as reasons with unknown codes" do
    reasons = described_class.evaluation(pb_rejection(messages: ["too different"])).reasons
    expect(reasons.map(&:to_h)).to eq([{ code: :unknown, code_value: nil, message: "too different", subject: nil,
                                         value: nil, limit: nil }])
  end

  it "leaves an optional number nil when the server did not send it, and keeps a zero it did send" do
    absent = described_class.evaluation(v1::EvaluateResponse.new(verdict: :VERDICT_EMBEDDED))
    expect([absent.similarity, absent.anchor_similarity]).to eq([nil, nil])
    zero = described_class.evaluation(v1::EvaluateResponse.new(similarity: 0.0, anchor_similarity: 0.0))
    expect([zero.similarity, zero.anchor_similarity]).to eq([0.0, 0.0])
  end

  it "decodes the scalar fields, the vector, and the quantity scores of an evaluation" do
    pb = accepted_pb(vector: [0.5, 0.25], measure_changed: true, quantities: [
                       v1::QuantityScore.new(field: "weight", change: :QUANTITY_CHANGE_MODIFIED, factor: 2.0,
                                             previous_unit: "g", unit: "oz", beyond_limit: true)
                     ])
    evaluation = described_class.evaluation(pb)
    expect(evaluation).to be_accepted.and be_stored
    expect([evaluation.vector, evaluation.revision, evaluation.measure_changed]).to eq([[0.5, 0.25], 2, true])
    expect(evaluation.field(:name).change).to eq(:unchanged)
    expect(evaluation.quantity(:weight).to_h).to include(change: :modified, factor: 2.0, previous_unit: "g",
                                                         unit: "oz", beyond_limit: true, zero_crossing: false)
    expect(evaluation.vector).to be_frozen
  end

  it "widens a float field as it is, without rounding" do
    evaluation = described_class.evaluation(accepted_pb(similarity: 0.97))
    expect(evaluation.similarity).to eq([0.97].pack("f").unpack1("f"))
  end

  it "reads an enum the generated code returns as a symbol or, for an unknown value, as an integer" do
    expect(described_class.enum(:VERDICT_ACCEPTED, "VERDICT_")).to eq([:accepted, 3])
    expect(described_class.enum(:VERDICT_UNSPECIFIED, "VERDICT_")).to eq([:unspecified, 0])
    expect(described_class.enum(77, "VERDICT_")).to eq([:unknown, 77])
    wire = v1::EvaluateResponse.decode(v1::EvaluateResponse.encode(v1::EvaluateResponse.new(verdict: 77)))
    expect(described_class.evaluation(wire).to_h).to include(verdict: :unknown, verdict_value: 77)
  end

  it "names the gRPC status of a failed import record and leaves it nil for one that was created" do
    failed = described_class.import_result(v1::ImportResponse.new(index: 1, id: "a", outcome: :IMPORT_OUTCOME_FAILED,
                                                                  status_code: 9, message: "other brand"))
    expect(failed).to be_failed
    expect([failed.index, failed.id, failed.status, failed.message])
      .to eq([1, "a", :failed_precondition, "other brand"])
    created = described_class.import_result(v1::ImportResponse.new(outcome: :IMPORT_OUTCOME_CREATED))
    expect(created).to be_created
    expect([created.status, created.id]).to eq([nil, nil])
    expect(described_class.import_result(v1::ImportResponse.new(outcome: :IMPORT_OUTCOME_EXISTS))).to be_exists
  end

  it "decodes neighbors, keeping an absent brand id nil" do
    pb = v1::FindSimilarResponse.new(neighbors: [v1::Neighbor.new(id: "a", brand_id: "b", similarity: 0.5),
                                                 v1::Neighbor.new(id: "c", similarity: 0.25)])
    expect(described_class.neighbors(pb).map(&:to_h)).to eq([{ id: "a", brand_id: "b", similarity: 0.5 },
                                                             { id: "c", brand_id: nil, similarity: 0.25 }])
  end

  it "decodes a match with its candidates, decision, and threshold" do
    candidate = v1::MatchCandidate.new(id: "a", similarity: 0.9, search_similarity: 0.8,
                                       fields: [v1::FieldScore.new(field: "name", change: :FIELD_CHANGE_ADDED)])
    result = described_class.match_result(v1::MatchResponse.new(candidates: [candidate], threshold: 0.75,
                                                                decision: :MATCH_DECISION_MATCHED))
    expect(result).to be_matched
    expect([result.threshold, result.candidates.first.fields.first.change]).to eq([0.75, :added])
    expect(result.candidates.first.brand_id).to be_nil
    unjudged = described_class.match_result(v1::MatchResponse.new(decision: :MATCH_DECISION_NOT_JUDGED))
    expect([unjudged.decision, unjudged.threshold, unjudged]).to eq([:not_judged, nil, unjudged])
    expect(unjudged).not_to be_matched
  end

  it "decodes a description, with absent thresholds nil" do
    description = described_class.description(description_pb)
    expect([description.model_fingerprint, description.anchor_threshold, description.match_threshold])
      .to eq(["fp", 0.75, nil])
    expect(description.fields.map(&:reject_below)).to eq([0.5, nil])
    expect(description.quantities.first.to_h).to eq(name: "weight", reject_above_factor: 2.0, reject_incomparable: true)
    expect(description.judging_digest).to eq("0123456789abcdef")
  end

  it "decodes a conversion, with no converted amount when the units measure different things" do
    same = described_class.conversion(v1::ConvertQuantityResponse.new(
                                        dimension: :DIMENSION_MASS, to_dimension: :DIMENSION_MASS,
                                        converted: v1::Quantity.new(min: 3500, max: 3500, unit: "mg")
                                      ))
    expect(same).to be_converted
    expect(same.converted).to eq(RecordSimilarity::Quantity.single(3500, "mg"))
    different = described_class.conversion(v1::ConvertQuantityResponse.new(dimension: :DIMENSION_MASS,
                                                                           to_dimension: :DIMENSION_VOLUME))
    expect(different).not_to be_converted
    expect(different.to_dimension).to eq(:volume)
  end

  it "decodes the unit table" do
    pb = v1::ListUnitsResponse.new(units: [v1::UnitDescription.new(spellings: %w[g gram], dimension: :DIMENSION_MASS,
                                                                   base_unit: "mg", factor: 1000.0)])
    expect(described_class.units(pb).first.to_h).to eq(spellings: %w[g gram], dimension: :mass, base_unit: "mg",
                                                       factor: 1000.0)
  end

  it "pairs each parsed amount with the text it was read from" do
    pb = v1::ParseAmountsResponse.new(amounts: [
                                        v1::ParsedAmount.new(quantity: v1::Quantity.new(min: 3.5, max: 3.5, unit: "g"),
                                                             dimension: :DIMENSION_MASS,
                                                             normalized: v1::Quantity.new(min: 3500, max: 3500,
                                                                                          unit: "mg")),
                                        v1::ParsedAmount.new(problem: :AMOUNT_PROBLEM_NO_UNIT)
                                      ])
    good, bad = described_class.parsed_amounts(["3.5 g", "3.5"], pb)
    expect([good.text, good.dimension, good.problem, good.normalized.unit]).to eq(["3.5 g", :mass, :unspecified, "mg"])
    expect(good).to be_amount
    expect([bad.text, bad.problem, bad.problem_value, bad.quantity, bad.dimension])
      .to eq(["3.5", :no_unit, 3, nil, :unspecified])
    expect(bad).not_to be_amount
  end
end

RSpec.describe RecordSimilarity::Errors do
  it "names a gRPC status code and calls any other number unknown" do
    expect([0, 3, 8, 14, 16].map { |n| described_class.code_symbol(n) })
      .to eq(%i[ok invalid_argument resource_exhausted unavailable unauthenticated])
    expect(described_class.code_symbol(1)).to eq(:cancelled)
    expect([17, -1].map { |n| described_class.code_symbol(n) }).to eq(%i[unknown unknown])
  end
end
