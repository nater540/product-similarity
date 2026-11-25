require "record_similarity/tasks/release"

RSpec.describe RecordSimilarity::Tasks::Release do
  it "accepts the tag of the version being released" do
    expect { described_class.check_tag("ruby-client-v#{RecordSimilarity::VERSION}") }.not_to raise_error
  end

  it "refuses a tag for another version or another component, naming both versions" do
    expect { described_class.check_tag("ruby-client-v9.9.9") }.to raise_error(ArgumentError, /9\.9\.9.*0\.1\.0/)
    expect { described_class.check_tag("v0.1.0") }.to raise_error(ArgumentError, /ruby-client-v/)
  end
end
