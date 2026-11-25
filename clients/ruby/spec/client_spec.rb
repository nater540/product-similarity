RSpec.describe RecordSimilarity::Client do
  V1 = Recordsimilarity::V1 unless defined?(V1)

  let(:servers) { [] }

  after do
    servers.each(&:stop)
    RecordSimilarity.reset!
  end

  def serve(&) = FakeServer.start(&).tap { |server| servers << server }

  it "sends a dry run with its record and returns the verdict as a value" do
    server = serve { |s| s.evaluate.answer(accepted_pb(similarity: 0.97)) }
    evaluation = client_for(server).evaluate({ id: "8841207", brand_id: "5512", fields: { name: "Gummies" } },
                                             mode: :dry_run)
    request = server.received.last[1]
    expect(evaluation).to be_accepted
    expect(request.mode).to eq(:WRITE_MODE_DRY_RUN)
    expect([request.record.id, request.record.brand_id, request.record.fields["name"]])
      .to eq(%w[8841207 5512 Gummies])
    expect(request.has_threshold?).to be(false)
  end

  it "accepts a record value or string keys, and refuses an unknown top-level key" do
    server = serve { |s| s.evaluate.answer(accepted_pb) }
    client = client_for(server)
    client.evaluate(RecordSimilarity::Record.new(id: "1", fields: { name: "a" }))
    client.evaluate({ "id" => "2", "fields" => { "name" => "b" } }, threshold: 0.8, return_vector: true)
    expect(server.received.map { |r| r[1].record.id }).to eq(%w[1 2])
    expect(server.received.last[1].threshold).to be_within(1e-6).of(0.8)
    expect(server.received.last[1].return_vector).to be(true)
    expect { client.evaluate({ idd: "1" }) }.to raise_error(ArgumentError)
  end

  it "refuses a record that is neither a Record nor a Hash before anything is sent" do
    server = serve { |s| s.evaluate.answer(accepted_pb) }
    expect { client_for(server).evaluate("sku-1") }
      .to raise_error(ArgumentError, "a record must be a RecordSimilarity::Record or a Hash, got a String")
    expect(server.received).to be_empty
  end

  it "refuses a per-call metadata key with the grpc- prefix before anything is sent" do
    server = serve { |s| s.describe.answer(Recordsimilarity::V1::DescribeResponse.new) }
    expect { client_for(server).describe(metadata: { "GRPC-Timeout" => "1S" }) }
      .to raise_error(ArgumentError, /metadata key "grpc-timeout"/)
    expect(server.received).to be_empty
  end

  it "searches around a stored id, within a brand, with a limit and a floor" do
    reply = V1::FindSimilarResponse.new(neighbors: [V1::Neighbor.new(id: "9", brand_id: "5", similarity: 0.9)])
    server = serve { |s| s.find_similar.answer(reply) }
    neighbors = client_for(server).find_similar(id: "1", brand_id: "5", limit: 3, min_similarity: 0.5)
    request = server.received.last[1]
    expect(neighbors.map(&:id)).to eq(["9"])
    expect([request.id, request.brand_id, request.limit]).to eq(["1", "5", 3])
    expect(request.min_similarity).to be_within(1e-6).of(0.5)
  end

  it "searches around a record, and sends nothing optional it was not given" do
    server = serve { |s| s.find_similar.answer(V1::FindSimilarResponse.new) }
    expect(client_for(server).find_similar(record: { fields: { name: "x" } })).to eq([])
    request = server.received.last[1]
    expect(request.record.fields["name"]).to eq("x")
    expect([request.has_brand_id?, request.has_min_similarity?, request.limit]).to eq([false, false, 0])
  end

  it "refuses both an id and a record, or neither, before anything is sent" do
    server = serve { |s| s.find_similar.answer(V1::FindSimilarResponse.new) }
    client = client_for(server)
    expect { client.find_similar(id: "1", record: { id: "1" }) }.to raise_error(ArgumentError, /exactly one/)
    expect { client.find_similar }.to raise_error(ArgumentError, /exactly one/)
    expect(server.received).to be_empty
  end

  it "raises NotFound when the stored id to search around does not exist" do
    server = serve { |s| s.find_similar.fail_with(GRPC::NotFound) }
    expect { client_for(server).find_similar(id: "nope") }.to raise_error(RecordSimilarity::NotFound)
  end

  it "says whether a delete removed anything" do
    server = serve { |s| s.delete.answer(V1::DeleteResponse.new(deleted: true)) }
    expect(client_for(server).delete("1", brand_id: "5")).to be(true)
    expect(server.received.last[1].brand_id).to eq("5")
    nothing = serve { |s| s.delete.answer(V1::DeleteResponse.new) }
    expect(client_for(nothing).delete("1")).to be(false)
    expect(nothing.received.last[1].has_brand_id?).to be(false)
  end

  it "sends a menu item under menu_item and reads the decision" do
    reply = V1::MatchResponse.new(decision: :MATCH_DECISION_NO_MATCH, threshold: 0.9)
    server = serve { |s| s.match.answer(reply) }
    result = client_for(server).match({ fields: { name: "Gummies" } }, limit: 2, brand_id: "5", threshold: 0.9)
    request = server.received.last[1]
    expect(result.candidates).to eq([])
    expect(result.decision).to eq(:no_match)
    expect([request.menu_item.fields["name"], request.limit, request.brand_id]).to eq(["Gummies", 2, "5"])
    expect(request.threshold).to be_within(1e-6).of(0.9)
  end

  it "raises FailedPrecondition, not a generic error, for a record stored under another brand" do
    server = serve { |s| s.evaluate.fail_with(GRPC::FailedPrecondition) }
    expect { client_for(server).evaluate({ id: "1", fields: {} }) }.to raise_error(RecordSimilarity::FailedPrecondition)
  end

  it "describes the server" do
    server = serve { |s| s.describe.answer(description_pb) }
    expect(client_for(server).describe.model_fingerprint).to eq("fp")
    expect(server.received.last[0]).to eq(:describe)
  end

  it "takes overrides over the configuration it is given, and validates them" do
    config = RecordSimilarity::Configuration.new.with(address: "127.0.0.1:1").validate!
    expect { described_class.new(config, address: "") }.to raise_error(RecordSimilarity::ConfigurationError)
    expect { described_class.new(config, nope: 1) }.to raise_error(RecordSimilarity::ConfigurationError)
  end

  it "memoizes one client per configuration and drops it on reset" do
    RecordSimilarity.configure { |c| c.address = "127.0.0.1:1" }
    first = RecordSimilarity.client
    expect(RecordSimilarity.client).to equal(first)
    RecordSimilarity.configure { |c| c.address = "127.0.0.1:2" }
    expect(RecordSimilarity.client).not_to equal(first)
    RecordSimilarity.reset!
  end

  it "passes deadline, metadata, and retries through to the invoker" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 1).then_answer(description_pb) }
    client = client_for(server)
    expect { client.describe(retries: false) }.to raise_error(RecordSimilarity::Unavailable)
    expect(server.received.size).to eq(1)
    client.describe(metadata: { "X-Call" => "yes" }, deadline: 3)
    expect(server.received.last.last).to include("x-call" => "yes")
    slow = serve { |s| s.describe.answer(description_pb, sleep: 1) }
    expect { client_for(slow).describe(deadline: 0.1, retries: false) }
      .to raise_error(RecordSimilarity::DeadlineExceeded)
  end
end
