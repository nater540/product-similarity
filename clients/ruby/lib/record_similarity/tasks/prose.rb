module RecordSimilarity
  module Tasks
    # Checks persisted prose for the dashes and British spellings the project does not allow. The words are written
    # here, so this file excludes itself from the default scan.
    module Prose
      # The patterns that are refused, each with the problem it names.
      # @return [Array<Array(Regexp, String)>]
      RULES = [
        [/\u2014/, "em dash"],
        [/\u2013/, "en dash"],
        [/&mdash;/i, "em dash entity"],
        [/&ndash;/i, "en dash entity"]
      ].freeze

      # British spellings, as whole words (a stem for the `-ise` family), case-insensitive.
      # @return [Regexp]
      BRITISH = /(?<![\w:])(?:behaviour|colour|favour|honour|labelled|cancelled|modelling|travelled|catalogue|centre|
                 licence|organis\w*|recognis\w*|analyse|analysing)\b/ix

      # The files and directories checked when no paths are given, relative to the gem's root.
      # @return [Array<String>]
      DEFAULT_PATHS = ["lib", "spec", "README.md", "record_similarity.gemspec"].freeze

      # Looks for refused text.
      #
      # @param paths [Array<String>] files, or directories whose `.rb` files are checked
      # @return [Array<String>] one `"path:line: problem"` per finding
      def self.check(paths)
        files(paths).flat_map { |file| findings(file) }
      end

      # @param paths [Array<String>] files or directories
      # @return [Array<String>] the files to read
      def self.files(paths)
        paths.flat_map { |path| File.directory?(path) ? Dir.glob(File.join(path, "**/*.rb")) : [path] }
             .reject { |f| f.include?("/generated/") || f == __FILE__ || File.expand_path(f) == __FILE__ }
             .select { |f| File.file?(f) }
      end

      # @param file [String] a path
      # @return [Array<String>] the findings in that file
      def self.findings(file)
        File.readlines(file, encoding: "UTF-8").each_with_index.filter_map do |line, index|
          problem = problem_in(line)
          "#{file}:#{index + 1}: #{problem}" if problem
        end
      end

      # One problem per line is enough to point at it.
      #
      # @param line [String] a line of text
      # @return [String, nil] the problem, or nil when the line is clean
      def self.problem_in(line)
        found = RULES.find { |pattern, _| line.match?(pattern) }
        return found.last if found

        # A word written entirely in capitals is gRPC's own name (`CANCELLED`), and `GRPC::` prefixes its constants.
        "British spelling" if line.scan(BRITISH).any? { |word| word != word.upcase }
      end
    end
  end
end
