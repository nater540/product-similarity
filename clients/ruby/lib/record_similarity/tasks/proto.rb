require "fileutils"
require "tmpdir"

module RecordSimilarity
  # Rake-time helpers; never required by the library itself.
  module Tasks
    # Generates the Ruby code from the server's `.proto`, which stays where it is and is never copied.
    module Proto
      # The directory holding the server's proto files.
      # @return [String]
      PROTO_DIR = File.expand_path("../../../../../crates/similarity-proto/proto", __dir__)

      # The checked-in generated code.
      # @return [String]
      GENERATED = File.expand_path("../generated", __dir__)

      # Runs `grpc_tools_ruby_protoc` on the proto file.
      #
      # @param into [String] the directory to write the generated files into
      # @return [nil]
      # @raise [RuntimeError] when the compiler fails
      def self.generate(into:)
        FileUtils.mkdir_p(into)
        ok = system("grpc_tools_ruby_protoc", "-I", PROTO_DIR, "--ruby_out=#{into}", "--grpc_out=#{into}",
                    "recordsimilarity/v1/similarity.proto")
        raise "grpc_tools_ruby_protoc failed" unless ok

        nil
      end

      # Generates into a temporary directory and compares with the checked-in code.
      #
      # @return [Array<String>] the paths (relative to the generated directory) that differ or are missing
      def self.stale_files
        Dir.mktmpdir do |dir|
          generate(into: dir)
          Dir.glob("**/*.rb", base: dir).sort.reject do |path|
            mine = File.join(GENERATED, path)
            File.exist?(mine) && File.binread(mine) == File.binread(File.join(dir, path))
          end
        end
      end
    end
  end
end
