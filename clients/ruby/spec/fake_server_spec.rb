RSpec.describe FakeServer do
  after { @server&.stop }

  def stub_for(server) = Recordsimilarity::V1::RecordSimilarity::Stub.new(server.address, :this_channel_is_insecure)

  it "fails a scripted number of times and then answers, recording each call" do
    @server = described_class.start do |script|
      script.describe.fail_with(GRPC::Unavailable, times: 2).then_answer(description_pb)
    end
    stub = stub_for(@server)
    request = Recordsimilarity::V1::DescribeRequest.new
    2.times { expect { stub.describe(request) }.to raise_error(GRPC::Unavailable) }
    expect(stub.describe(request)).to eq(description_pb)
    expect(@server.received.map(&:first)).to eq(%i[describe describe describe])
  end

  it "answers an unscripted call with unimplemented" do
    @server = described_class.start { |_script| nil }
    expect { stub_for(@server).describe(Recordsimilarity::V1::DescribeRequest.new) }
      .to raise_error(GRPC::Unimplemented)
  end

  it "answers each request of a bidirectional stream and records them as an array" do
    @server = described_class.start do |script|
      script.import.answer { |_request| Recordsimilarity::V1::ImportResponse.new }
    end
    requests = [Recordsimilarity::V1::ImportRequest.new, Recordsimilarity::V1::ImportRequest.new]
    expect(stub_for(@server).import(requests).to_a.size).to eq(2)
    expect(@server.received.first[1].size).to eq(2)
  end

  it "stops twice without error" do
    @server = described_class.start { |_script| nil }
    2.times { @server.stop }
  end
end
