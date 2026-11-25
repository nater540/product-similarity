require "record_similarity/version"

module RecordSimilarity
  module Tasks
    # Guards the release workflow: the pushed tag must name the version in `version.rb`, so that a tag cannot publish
    # a gem whose version says something else.
    module Release
      # The prefix every release tag of this gem starts with, which keeps other components' tags out.
      # @return [String]
      PREFIX = "ruby-client-v".freeze

      # @param tag [String] the pushed tag, such as `ruby-client-v0.1.0`
      # @return [nil]
      # @raise [ArgumentError] when the tag is not `ruby-client-v` followed by exactly the gem's version
      def self.check_tag(tag)
        expected = "#{PREFIX}#{RecordSimilarity::VERSION}"
        return if tag == expected

        reason = tag.start_with?(PREFIX) ? "" : " (a release tag must start with #{PREFIX})"
        raise ArgumentError, "got tag #{tag}, expected #{expected}#{reason}"
      end
    end
  end
end
