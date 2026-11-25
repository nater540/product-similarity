require "record_similarity/trace_propagation"

RSpec.describe RecordSimilarity::TracePropagation do
  let(:propagation) do
    Class.new do
      def inject(carrier) = carrier["traceparent"] = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    end.new
  end
  let(:metadata) { {} }

  def run(shape, **args)
    described_class.new.public_send(shape, **args, metadata:) { :sent }
  end

  it "reports that propagation is unavailable without OpenTelemetry" do
    hide_const("OpenTelemetry")
    expect(described_class.available?).to be(false)
  end

  it "injects the current context into the metadata of all four call shapes and then makes the call" do
    stub_const("OpenTelemetry", double(propagation:))
    %i[request_response client_streamer server_streamer bidi_streamer].each do |shape|
      metadata.clear
      expect(run(shape)).to eq(:sent)
      expect(metadata).to include("traceparent" => a_string_starting_with("00-0af7"))
    end
  end

  it "adds nothing and still makes the call when OpenTelemetry is absent" do
    hide_const("OpenTelemetry")
    expect(run(:request_response)).to eq(:sent)
    expect(metadata).to be_empty
  end
end
