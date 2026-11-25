require "json"
require "tmpdir"

RSpec.describe "RecordSimilarity::Client#import" do
  V1 = Recordsimilarity::V1 unless defined?(V1)

  let(:servers) { [] }
  let(:dir) { Dir.mktmpdir }

  after do
    servers.each(&:stop)
    FileUtils.remove_entry(dir)
    RecordSimilarity.reset!
  end

  def serve(&) = FakeServer.start(&).tap { |server| servers << server }

  def write_tmp(text)
    File.join(dir, "export.ndjson").tap { |path| File.write(path, text) }
  end

  # Answers each request by its id: "dup" exists, "bad" fails INVALID_ARGUMENT, anything else is created.
  def answering(server_script)
    count = -1
    server_script.import.answer do |item|
      count += 1
      id = item.record.id
      case id
      when "dup" then V1::ImportResponse.new(index: count, id:, outcome: :IMPORT_OUTCOME_EXISTS)
      when "bad"
        V1::ImportResponse.new(index: count, id:, outcome: :IMPORT_OUTCOME_FAILED, status_code: 3,
                               message: "name is blank")
      else V1::ImportResponse.new(index: count, id:, outcome: :IMPORT_OUTCOME_CREATED)
      end
    end
  end

  def rec(id) = RecordSimilarity::Record.new(id:, fields: { name: "n#{id}" })

  it "streams every record and tallies created, already stored, and failed, in the order they were sent" do
    server = serve { |s| answering(s) }
    summary = client_for(server).import([rec("1"), rec("dup"), rec("bad"), rec("2")])
    expect([summary.sent, summary.created, summary.exists, summary.failed]).to eq([4, 2, 1, 1])
    expect(summary.elapsed_s).to be >= 0
    expect(summary).not_to be_ok
    expect(server.received.map(&:first)).to eq([:import])
    expect(server.received.first[1].map { |r| r.record.id }).to eq(%w[1 dup bad 2])
  end

  it "yields each result as it arrives, before the stream ends" do
    server = serve { |s| answering(s) }
    seen = []
    summary = client_for(server).import([rec("1"), rec("2")]) { |result| seen << [result.index, result.outcome] }
    expect(seen).to eq([[0, :created], [1, :created]])
    expect(summary).to be_ok
  end

  it "keeps going after a record the server refuses, and names its status and sentence" do
    server = serve { |s| answering(s) }
    summary = client_for(server).import([rec("bad"), rec("1")])
    failure = summary.failures.first
    expect([failure.status, failure.message, failure.id]).to eq([:invalid_argument, "name is blank", "bad"])
    expect(summary.created).to eq(1)
    expect(summary.failures).to be_frozen
  end

  it "reads an enumerable lazily, taking no record before the stream asks for it" do
    server = serve { |s| answering(s) }
    release = Queue.new
    source = Enumerator.new do |out|
      out << rec("1")
      # An implementation that reads everything first blocks here, before any answer can fill the queue.
      raise "the source was drained before the first answer arrived" unless release.pop(timeout: 2)

      out << rec("2")
    end
    seen = []
    client_for(server).import(source) do |result|
      seen << result.id
      release << true
    end
    expect(seen).to eq(%w[1 2])
    expect(server.received.size).to eq(1)
  end

  it "stops pulling records when the caller's block raises" do
    server = serve { |s| answering(s) }
    taken = 0
    source = Enumerator.new do |out|
      5000.times do |i|
        taken += 1
        out << rec(i.to_s)
      end
    end
    expect { client_for(server).import(source) { raise "enough" } }.to raise_error("enough")
    sleep 0.5
    expect(taken).to be < 500
  end

  it "accepts ImportRecord, Record, and export hashes, with string or symbol keys" do
    server = serve { |s| answering(s) }
    anchor = RecordSimilarity::Original.new(fields: { name: "o" })
    weight = { "value" => 3.5, "unit" => "g" }
    items = [RecordSimilarity::ImportRecord.new(record: rec("1"), anchor:), rec("2"),
             { "id" => "3", "brand_id" => "9", "record" => { "name" => "C", "weight_per_item" => weight },
               "anchor" => { "name" => "c" } },
             { id: "4", record: { name: "D" } }]
    client_for(server).import(items)
    sent = server.received.first[1]
    expect(sent.map { |r| r.record.id }).to eq(%w[1 2 3 4])
    expect(sent[0].anchor.fields["name"]).to eq("o")
    expect(sent[1].has_anchor?).to be(false)
    expect([sent[2].record.brand_id, sent[2].record.fields["name"], sent[2].record.quantities["weight_per_item"].unit])
      .to eq(%w[9 C g])
    expect(sent[2].anchor.fields["name"]).to eq("c")
  end

  it "refuses an item of another kind, naming its index" do
    server = serve { |s| answering(s) }
    expect { client_for(server).import([rec("1"), 42]) }.to raise_error(ArgumentError, /item 1/)
  end

  it "surfaces an error the record source raises as that same error, and the server keeps what came before it" do
    server = serve { |s| answering(s) }
    source = Enumerator.new do |out|
      out << rec("1")
      out << rec("2")
      raise IOError, "the cursor was closed"
    end
    expect { client_for(server).import(source) }.to raise_error(IOError, "the cursor was closed")
    expect(server.received.first[1].map { |r| r.record.id }).to eq(%w[1 2])
  end

  it "never retries an import, even for a status the policy would retry" do
    server = serve { |s| s.import.fail_with(GRPC::Unavailable).then_answer(V1::ImportResponse.new(id: "1")) }
    expect { client_for(server).import([rec("1")]) }.to raise_error(RecordSimilarity::Unavailable)
  end

  describe "#import_file" do
    it "streams the file's lines, skipping blank ones" do
      server = serve { |s| answering(s) }
      path = write_tmp(%({"id": "1", "record": {"name": "A"}}\n\n   \n{"id": "dup", "record": {"name": "B"}}\n))
      summary = client_for(server).import_file(path)
      expect([summary.sent, summary.created, summary.exists]).to eq([2, 1, 1])
      expect(server.received.size).to eq(1)
    end

    it "refuses an export file with an unknown top-level key, naming the line, and sends nothing" do
      server = serve { |s| answering(s) }
      path = write_tmp(%({"id": "1", "record": {"name": "A"}}\n{"id": "2", "recrod": {"name": "B"}}\n))
      expect { client_for(server).import_file(path) }.to raise_error(ArgumentError, /line 2.*recrod/)
      expect(server.received).to be_empty
    end

    it "refuses invalid JSON, a line that is not an object, and a missing record, naming the line" do
      server = serve { |s| answering(s) }
      client = client_for(server)
      expect { client.import_file(write_tmp(%({"id": "1", "record": {"name": "A"}}\n{oops\n))) }
        .to raise_error(ArgumentError, /\Aline 2: not valid JSON\z/)
      expect { client.import_file(write_tmp(%([1]\n))) }.to raise_error(ArgumentError, /line 1.*object/)
      expect { client.import_file(write_tmp(%({"id": "1"}\n))) }.to raise_error(ArgumentError, /line 1.*record/)
      expect(server.received).to be_empty
    end

    it "yields results to a block" do
      server = serve { |s| answering(s) }
      path = write_tmp(%({"id": "1", "record": {"name": "A"}}\n))
      seen = []
      client_for(server).import_file(path) { |result| seen << result.id }
      expect(seen).to eq(%w[1])
    end
  end
end
