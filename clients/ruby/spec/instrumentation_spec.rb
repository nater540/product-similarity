RSpec.describe RecordSimilarity::Instrumentation do
  let(:event) do
    RecordSimilarity::CallEvent.new(service: :records, method: :describe, attempt: 1, duration_s: 0.01, status: :ok,
                                    retrying: false)
  end

  it "calls every subscriber, and logs and swallows what one raises, once for each subscriber" do
    out = StringIO.new
    seen = []
    bad = ->(_event) { raise ArgumentError, "boom" }
    2.times { described_class.publish([bad, seen.method(:push)], event, logger: Logger.new(out)) }
    expect(seen).to eq([event, event])
    expect(out.string.scan("boom").size).to eq(1)
    expect(out.string).to include("Proc", "ArgumentError")
  end

  it "publishes to ActiveSupport::Notifications with the event's attributes when it is loaded" do
    notifications = class_double("ActiveSupport::Notifications", instrument: nil)
    stub_const("ActiveSupport::Notifications", notifications)
    described_class::ActiveSupportNotifications.call(event)
    expect(notifications).to have_received(:instrument).with("call.record_similarity", event.to_h)
  end

  it "does nothing when ActiveSupport::Notifications is not loaded" do
    hide_const("ActiveSupport")
    expect(described_class::ActiveSupportNotifications.call(event)).to be_nil
  end
end
