RSpec.describe RecordSimilarity::Errors do
  def from(status, attempts: 1)
    described_class.from_grpc(status, attempts: attempts)
  end

  it "maps each status the server documents to its own class, keeping the details and the attempts" do
    error = from(GRPC::FailedPrecondition.new("belongs to brand 7"), attempts: 1)
    expect(error).to be_a(RecordSimilarity::FailedPrecondition)
    expect([error.code, error.details, error.attempts]).to eq([:failed_precondition, "belongs to brand 7", 1])
    expect(error.message).to eq("failed_precondition: belongs to brand 7")
  end

  it "gives every documented status its own class and code" do
    expected = {
      1 => [RecordSimilarity::Canceled, :cancelled], 3 => [RecordSimilarity::InvalidArgument, :invalid_argument],
      4 => [RecordSimilarity::DeadlineExceeded, :deadline_exceeded], 5 => [RecordSimilarity::NotFound, :not_found],
      8 => [RecordSimilarity::Overloaded, :resource_exhausted],
      9 => [RecordSimilarity::FailedPrecondition, :failed_precondition],
      10 => [RecordSimilarity::Conflict, :aborted], 12 => [RecordSimilarity::Unimplemented, :unimplemented],
      13 => [RecordSimilarity::Internal, :internal], 14 => [RecordSimilarity::Unavailable, :unavailable]
    }
    expected.each do |number, (klass, code)|
      error = from(GRPC::BadStatus.new(number, "x"))
      expect(error.class).to eq(klass)
      expect(error.code).to eq(code)
    end
  end

  it "says only a full queue, a missed deadline, a conflict, and an unreachable store are worth retrying" do
    retryable = [8, 4, 10, 14]
    (0..16).each do |number|
      expect(from(GRPC::BadStatus.new(number, "x")).retryable?).to eq(retryable.include?(number))
    end
  end

  it "maps a status code it does not know to UnknownStatus rather than raising" do
    error = from(GRPC::BadStatus.new(99, "odd"))
    expect(error).to be_a(RecordSimilarity::UnknownStatus)
    expect([error.code, error.details]).to eq([:unknown, "odd"])
    expect(from(GRPC::BadStatus.new(7, "no")).code).to eq(:permission_denied)
  end

  it "keeps the trailing metadata as a frozen hash" do
    error = from(GRPC::Unavailable.new("down", { "retry" => "1" }))
    expect(error.metadata).to eq({ "retry" => "1" })
    expect(error.metadata).to be_frozen
  end

  it "refuses anything that is not a gRPC status" do
    expect { from(StandardError.new("x")) }.to raise_error(ArgumentError)
  end
end
