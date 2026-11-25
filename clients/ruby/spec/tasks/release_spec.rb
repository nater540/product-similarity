require "record_similarity/tasks/release"

RSpec.describe RecordSimilarity::Tasks::Release do
  it "accepts the tag of the version being released" do
    expect { described_class.check_tag("ruby-client-v#{RecordSimilarity::VERSION}") }.not_to raise_error
  end

  it "refuses a tag for another version, naming both versions" do
    expect { described_class.check_tag("ruby-client-v9.9.9") }
      .to raise_error(ArgumentError, /9\.9\.9.*#{Regexp.escape(RecordSimilarity::VERSION)}/)
  end

  it "refuses another component's tag, naming the prefix a release tag needs" do
    expect { described_class.check_tag("v#{RecordSimilarity::VERSION}") }.to raise_error(ArgumentError, /ruby-client-v/)
  end
end
