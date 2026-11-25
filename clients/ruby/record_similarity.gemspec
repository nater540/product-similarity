require_relative "lib/record_similarity/version"

Gem::Specification.new do |spec|
  spec.name = "record_similarity"
  spec.version = RecordSimilarity::VERSION
  spec.authors = ["Nate Strandberg"]
  spec.summary = "A Ruby client for the record-similarity gRPC server."
  spec.description = ["Calls every RPC of the record-similarity server (evaluate, find similar, delete, import, match,",
                      "describe, quantities, health) with typed values, retries, and hooks."].join(" ")
  spec.homepage = "https://github.com/nater540/product-similarity"
  spec.license = "Nonstandard"
  spec.required_ruby_version = ">= 3.4"

  # Published to GitHub Packages and never to rubygems.org, since it names internal services; `github_repo` ties the
  # package to its repository.
  spec.metadata["allowed_push_host"] = "https://rubygems.pkg.github.com/nater540"
  spec.metadata["github_repo"] = "ssh://github.com/nater540/product-similarity"
  spec.metadata["rubygems_mfa_required"] = "true"

  spec.files = Dir.chdir(__dir__) { `git ls-files -z`.split("\x0").grep(%r{\A(lib/.+\.rb|README\.md)\z}) }
  spec.require_paths = ["lib"]

  # Wide ranges, so that an application that locks older releases (grpc 1.81 and google-protobuf 4.32 are checked) can
  # take the gem; the generated code is still made by the development `grpc-tools`.
  spec.add_dependency "google-protobuf", ">= 4.32", "< 5"
  spec.add_dependency "grpc", ">= 1.81", "< 2"

  spec.add_development_dependency "grpc-tools", "~> 1.85"
  spec.add_development_dependency "rspec", "~> 3.13"
  spec.add_development_dependency "rubocop", "~> 1.92"
  spec.add_development_dependency "yard", "~> 0.9"
end
