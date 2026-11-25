module RecordSimilarity
  # The base class of every error this gem raises on purpose.
  class Error < StandardError; end

  # Raised when the client's configuration is refused, with a message that names the attribute path and the value.
  class ConfigurationError < Error; end
end
