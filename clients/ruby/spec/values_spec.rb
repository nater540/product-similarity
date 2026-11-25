RSpec.describe RecordSimilarity::Record do
  it "turns symbol keys into strings and leaves out nil values" do
    record = described_class.new(id: "1", fields: { name: "Blueberry Gummies", description: nil })
    expect(record.fields).to eq("name" => "Blueberry Gummies")
  end

  it "refuses a field whose value is not a string, naming the field, before anything is sent" do
    expect { described_class.new(fields: { name: 42 }) }.to raise_error(ArgumentError, /field `name`/)
  end

  it "names the class of a refused value and never its text, which may be a record's" do
    expect { described_class.new(fields: { name: ["Blue Dream"] }) }
      .to raise_error(ArgumentError, "field `name` must be a String, got an Array")
    expect { described_class.new(brand_id: ["5512"]) }
      .to raise_error(ArgumentError, "brand_id must be nil or a String, got an Array")
  end

  it "refuses an id or brand id that is neither nil nor a string" do
    expect { described_class.new(id: 1) }.to raise_error(ArgumentError, /id/)
    expect { described_class.new(brand_id: :b) }.to raise_error(ArgumentError, /brand_id/)
  end

  it "coerces quantity hashes, leaves out nil ones, and freezes both hashes" do
    record = described_class.new(quantities: { "weight" => { value: 3.5, unit: "g" }, thc: nil })
    expect(record.quantities).to eq("weight" => RecordSimilarity::Quantity.single(3.5, "g"))
    expect(record.fields).to be_frozen
    expect(record.quantities).to be_frozen
  end

  it "defaults to no id, no brand, and empty hashes" do
    record = described_class.new
    expect([record.id, record.brand_id, record.fields, record.quantities]).to eq([nil, nil, {}, {}])
  end
end

RSpec.describe RecordSimilarity::Original do
  it "normalizes its fields and quantities as a record does" do
    original = described_class.new(fields: { name: "A" }, quantities: { w: { min: 1, max: 2, unit: "g" } })
    expect(original.fields).to eq("name" => "A")
    expect(original.quantities["w"]).to eq(RecordSimilarity::Quantity.range(1, 2, "g"))
  end
end

RSpec.describe RecordSimilarity::ImportRecord do
  it "holds a record and an optional anchor" do
    record = RecordSimilarity::Record.new(id: "1")
    expect(described_class.new(record:).anchor).to be_nil
  end

  it "refuses a record that is not a Record, and an anchor that is neither nil nor an Original, naming which" do
    record = RecordSimilarity::Record.new(id: "1")
    expect { described_class.new(record: { id: "1" }) }.to raise_error(ArgumentError, /record: must be a Record/)
    expect { described_class.new(record:, anchor: { name: "A" }) }
      .to raise_error(ArgumentError, /anchor: must be nil or an Original/)
  end
end

RSpec.describe RecordSimilarity::Quantity do
  it "reads a quantity in either form the export file uses" do
    expect(described_class.coerce({ "value" => 3.5, "unit" => "g" })).to eq(described_class.single(3.5, "g"))
    expect(described_class.coerce({ min: 18, max: 22, unit: "%" })).to eq(described_class.range(18, 22, "%"))
  end

  it "passes a quantity through and tells a single value from a range" do
    quantity = described_class.single(1, "g")
    expect(described_class.coerce(quantity)).to equal(quantity)
    expect(quantity).to be_single
    expect(described_class.range(1, 2, "g")).not_to be_single
  end

  it "refuses an amount that is not a number, but leaves a negative or backwards one for the server to judge" do
    expect { described_class.single("3.5", "g") }.to raise_error(ArgumentError, /number/)
    expect { described_class.single(nil, "g") }.to raise_error(ArgumentError, /number/)
    expect(described_class.range(5, 1, "g").min).to eq(5.0)
    expect(described_class.single(Rational(1, 2), "g").min).to eq(0.5)
  end

  it "refuses a unit that is not a string" do
    expect { described_class.single(1, :g) }.to raise_error(ArgumentError, /unit/)
  end

  it "refuses a hash of any other shape, naming what was wrong" do
    expect { described_class.coerce({ value: 1 }) }.to raise_error(ArgumentError, /unit/)
    expect { described_class.coerce({ value: 1, min: 1, unit: "g" }) }.to raise_error(ArgumentError, /value/)
    expect { described_class.coerce({ value: 1, unit: "g", extra: 1 }) }.to raise_error(ArgumentError, /extra/)
    expect { described_class.coerce(5) }.to raise_error(ArgumentError, /quantity/)
  end

  it "names the class of a value it cannot read and never the value itself" do
    expect { described_class.coerce("3.5 g of Blue Dream") }
      .to raise_error(ArgumentError, "a quantity must be a Quantity or a Hash, got a String")
    expect { described_class.single("3.5", "g") }
      .to raise_error(ArgumentError, "a quantity amount must be a number, got a String")
  end
end
