RSpec.describe RecordSimilarity::Tasks::Prose do
  # The forbidden text is built from escapes and pieces, so that this spec passes its own check.
  let(:entities) { %w[mdash ndash].map { |name| "&#{name};" }.join(" ") }
  let(:british) { %w[behav iour].join }

  it "reports an em dash, an en dash, their entities, and a British spelling with file and line" do
    file = write_tmp("ok line\nbad \u2014 one\nbad \u2013 two\n#{entities}\nits #{british}\n")
    expect(described_class.check([file]).size).to eq(4)
    expect(described_class.check([file]).first).to start_with("#{file}:2:")
  end

  it "lets gRPC's own capitalized names through" do
    file = write_tmp("GRPC::#{%w[Cancel led].join} and #{%w[CANCEL LED].join}\n")
    expect(described_class.check([file])).to be_empty
  end
end
