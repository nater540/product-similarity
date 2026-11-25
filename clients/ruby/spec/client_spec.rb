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

  it "applies the deadline, metadata, and retries given to with to every call made through it" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 1).then_answer(description_pb) }
    client = client_for(server)
    expect { client.with(retries: false).describe }.to raise_error(RecordSimilarity::Unavailable)
    expect(server.received.size).to eq(1)
    client.with(metadata: { "X-Call" => "yes" }, deadline: 3).describe
    expect(server.received.last.last).to include("x-call" => "yes")
    slow = serve { |s| s.describe.answer(description_pb, sleep: 1) }
    expect { client_for(slow).with(deadline: 0.1, retries: false).describe }
      .to raise_error(RecordSimilarity::DeadlineExceeded)
  end

  it "shares the receiver's transport and invoker when scoped, so that with opens no second channel" do
    server = serve { |s| s.list_units.answer(V1::ListUnitsResponse.new) }
    allow(RecordSimilarity::Transport).to receive(:new).and_call_original
    allow(RecordSimilarity::Invoker).to receive(:new).and_call_original
    client = client_for(server)
    scoped = client.with(deadline: 2).with(retries: false)
    expect(scoped.quantities.units).to eq([])
    expect(scoped.health).to be_a(RecordSimilarity::Health)
    expect(RecordSimilarity::Transport).to have_received(:new).once
    expect(RecordSimilarity::Invoker).to have_received(:new).once
    expect(scoped).to be_a(described_class)
    expect(scoped.quantities).to equal(scoped.quantities)
    expect(scoped.quantities).not_to equal(client.quantities)
  end

  it "passes a scope's options to its quantities and health, and leaves the receiver's alone" do
    server = serve do |s|
      s.list_units.answer(V1::ListUnitsResponse.new)
      s.check.answer(Grpc::Health::V1::HealthCheckResponse.new(status: :SERVING))
    end
    client = client_for(server)
    scoped = client.with(metadata: { "x-scope" => "1" })
    scoped.quantities.units
    scoped.health.status
    client.quantities.units
    expect(server.received.map { |r| r.last["x-scope"] }).to eq(["1", "1", nil])
  end

  it "merges chained with calls, a given keyword replacing that option and metadata merging key by key" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 1).then_answer(description_pb) }
    scoped = client_for(server).with(retries: false, metadata: { "X-A" => "1", "x-b" => "1" })
                               .with(metadata: { "X-B" => "2" }).with(deadline: 3)
    expect { scoped.describe }.to raise_error(RecordSimilarity::Unavailable)
    expect(server.received.last.last).to include("x-a" => "1", "x-b" => "2")
    slow = serve { |s| s.describe.answer(description_pb, sleep: 1) }
    expect { client_for(slow).with(deadline: 0.1).with(metadata: { "x-c" => "3" }).describe }
      .to raise_error(RecordSimilarity::DeadlineExceeded)
  end

  it "refuses a bad option at with, naming the keyword, before anything is sent" do
    server = serve { |s| s.describe.answer(description_pb) }
    client = client_for(server)
    expect { client.with(deadline: "soon") }.to raise_error(ArgumentError, /\Adeadline: /)
    expect { client.with(deadline: Float::INFINITY) }.to raise_error(ArgumentError, /\Adeadline: /)
    expect { client.with(retries: "no") }.to raise_error(ArgumentError, /\Aretries: /)
    expect { client.with(metadata: [%w[x-a 1]]) }.to raise_error(ArgumentError, /\Ametadata: /)
    expect { client.with(metadata: { "x-a" => 1 }) }.to raise_error(ArgumentError, /\Ametadata: .*an Integer/)
    expect { client.with(metadata: { "GRPC-Timeout" => "1S" }) }
      .to raise_error(ArgumentError, /metadata key "grpc-timeout" is reserved by gRPC/)
    expect { client.with(deadlines: 1) }.to raise_error(ArgumentError, /deadlines/)
    expect(server.received).to be_empty
  end

  it "ignores retries: for an import and a health check, which are never retried" do
    server = serve do |s|
      s.import.fail_with(GRPC::Unavailable).then_answer(V1::ImportResponse.new(id: "1"))
      s.check.fail_with(GRPC::Unavailable, times: 2)
    end
    client = client_for(server).with(retries: true)
    records = [RecordSimilarity::Record.new(id: "1", fields: { name: "a" })]
    expect { client.import(records) }.to raise_error(RecordSimilarity::Unavailable)
    expect { client.health.status }.to raise_error(RecordSimilarity::Unavailable)
    expect(server.received.size).to eq(1)
    expect(client.with(retries: false).health.ready?).to be(false)
    expect(client.with(retries: false).import(records).sent).to eq(1)
    expect(server.received.map(&:first)).to eq(%i[check check import])
  end

  it "keeps the configured deadlines and retry policy on a client that with never scoped" do
    flaky = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 1).then_answer(description_pb) }
    expect(client_for(flaky).describe.model_fingerprint).to eq("fp")
    expect(flaky.received.size).to eq(2)
    slow = serve { |s| s.describe.answer(description_pb, sleep: 1) }
    expect { client_for(slow, deadlines: { describe: 0.1 }, retry_policy: { max_attempts: 1 }).describe }
      .to raise_error(RecordSimilarity::DeadlineExceeded)
  end

  it "closes the shared transport from a scoped client, which is the same as closing the original" do
    transport = instance_double(RecordSimilarity::Transport, close: nil)
    allow(RecordSimilarity::Transport).to receive(:new).and_return(transport)
    expect(described_class.new(RecordSimilarity::Configuration.new).with(deadline: 1).close).to be_nil
    expect(transport).to have_received(:close).once
  end
end
