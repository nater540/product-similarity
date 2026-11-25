module RecordSimilarity
  # What an import did, counted from the server's answers, one for each record sent.
  #
  # @!attribute [r] sent
  #   @return [Integer] how many records were answered
  # @!attribute [r] created
  #   @return [Integer] how many were stored
  # @!attribute [r] exists
  #   @return [Integer] how many were already stored, and left as they were
  # @!attribute [r] failed
  #   @return [Integer] how many were refused
  # @!attribute [r] failures
  #   @return [Array<ImportResult>] the refused records' results, frozen
  # @!attribute [r] elapsed_s
  #   @return [Float] seconds from the start of the stream to its end
  ImportSummary = Data.define(:sent, :created, :exists, :failed, :failures, :elapsed_s) do
    # @return [Boolean] whether no record was refused
    def ok? = failed.zero?
  end
end
