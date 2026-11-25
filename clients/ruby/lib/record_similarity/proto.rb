# The generated files require each other by a path relative to their own directory.
$LOAD_PATH << File.expand_path("generated", __dir__)

require "recordsimilarity/v1/similarity_pb"
require "recordsimilarity/v1/similarity_services_pb"
require "grpc/health/v1/health_services_pb"
