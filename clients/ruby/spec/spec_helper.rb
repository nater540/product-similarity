require "logger"
require "tempfile"

require "record_similarity"
require "record_similarity/tasks/proto"
require "record_similarity/tasks/prose"
require "record_similarity/tasks/release"

Dir[File.join(__dir__, "support", "*.rb")].each { |file| require file }

module TmpFiles
  # Writes `text` to a temporary file that is removed after the example.
  #
  # @param text [String] the file's contents
  # @return [String] the file's path
  def write_tmp(text)
    file = Tempfile.new("record_similarity_spec")
    file.write(text)
    file.close
    (@tmp_files ||= []) << file
    file.path
  end
end

RSpec.configure do |config|
  config.include TmpFiles
  config.after { @tmp_files&.each(&:unlink) }
  config.expect_with(:rspec) { |c| c.syntax = :expect }
  config.disable_monkey_patching!
end
