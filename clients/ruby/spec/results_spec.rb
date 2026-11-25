RSpec.describe RecordSimilarity::Evaluation do
  def evaluation(**overrides)
    defaults = { verdict: :accepted, verdict_value: 3, similarity: 0.9, threshold: 0.8, fields: [],
                 anchor_similarity: nil, stored: true, reasons: [], vector: [], revision: 1, quantities: [],
                 measure_changed: false }
    described_class.new(**defaults, **overrides)
  end

  it "answers the question each verdict predicate names" do
    expect(evaluation).to be_accepted.and be_stored
    expect(evaluation(verdict: :rejected)).to be_rejected
    expect(evaluation(verdict: :created)).to be_created
    expect(evaluation(verdict: :embedded)).to be_embedded
    expect(evaluation(verdict: :rejected, stored: false)).not_to be_stored
  end

  it "finds a field or a quantity by name, as a string or a symbol, and gives nil for one it does not have" do
    field = RecordSimilarity::FieldScore.new(field: "name", change: :unchanged, change_value: 1, similarity: 1.0,
                                             weight: 1.0, below_floor: false)
    quantity = RecordSimilarity::QuantityScore.new(field: "weight", change: :added, change_value: 3, factor: nil,
                                                   zero_crossing: false, incomparable: false, previous_unit: nil,
                                                   unit: "g", beyond_limit: false)
    evaluation = evaluation(fields: [field], quantities: [quantity])
    expect([evaluation.field(:name), evaluation.field("brand")]).to eq([field, nil])
    expect([evaluation.quantity("weight"), evaluation.quantity(:thc)]).to eq([quantity, nil])
  end

  it "is immutable" do
    expect { evaluation.instance_variable_set(:@stored, false) }.to raise_error(FrozenError)
  end
end
