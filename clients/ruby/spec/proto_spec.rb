RSpec.describe "the generated code" do
  it "loads both services and the health service" do
    expect(Recordsimilarity::V1::RecordSimilarity::Stub.instance_methods)
      .to include(:evaluate, :find_similar, :delete, :import, :match, :describe)
    expect(Recordsimilarity::V1::Quantities::Stub.instance_methods).to include(:compare, :convert, :list_units, :parse)
    expect(defined?(Grpc::Health::V1::Health::Stub)).to eq("constant")
  end

  it "matches what the proto generates today" do
    expect(RecordSimilarity::Tasks::Proto.stale_files).to be_empty
  end
end
