require "logger"

module RecordSimilarity
  # What one attempt of one call reports to instrumentation. It carries nothing a request held: no record text, brand
  # id, or score.
  #
  # @!attribute [r] service
  #   @return [Symbol] `:records`, `:quantities`, or `:health`
  # @!attribute [r] method
  #   @return [Symbol] the call, such as `:describe`
  # @!attribute [r] attempt
  #   @return [Integer] the attempt, from 1
  # @!attribute [r] duration_s
  #   @return [Float] seconds the attempt took
  # @!attribute [r] status
  #   @return [Symbol] `:ok` or the status code, such as `:unavailable`
  # @!attribute [r] retrying
  #   @return [Boolean] whether another attempt follows
  # rubocop:disable-next Lint/DataDefineOverride -- the brief names the member `method`
  CallEvent = Data.define(:service, :method, :attempt, :duration_s, :status, :retrying)

  # Delivers {CallEvent}s to the callables in `Configuration#instrumentation`.
  module Instrumentation
    @warned = ObjectSpace::WeakMap.new
    @lock = Mutex.new

    # Calls each subscriber with the event. A subscriber that raises is logged once (its class and the error, nothing
    # of the request) and does not stop the others or the call.
    #
    # @param subscribers [Array<#call>] the callables to tell
    # @param event [CallEvent] what happened
    # @param logger [Logger, nil] where a subscriber's failure is reported
    # @return [nil]
    def self.publish(subscribers, event, logger:)
      subscribers.each do |subscriber|
        subscriber.call(event)
      rescue StandardError => e
        warn_once(subscriber, e, logger)
      end
      nil
    end

    # @param subscriber [#call] the callable that raised
    # @param error [StandardError] what it raised
    # @param logger [Logger, nil] the logger, if any
    # @return [void]
    def self.warn_once(subscriber, error, logger)
      first = @lock.synchronize { @warned[subscriber] ? false : (@warned[subscriber] = true) }
      return unless first

      logger&.warn("record_similarity instrumentation subscriber #{subscriber.class} raised " \
                   "#{error.class}: #{error.message}")
    end
    private_class_method :warn_once

    # A subscriber that publishes `call.record_similarity` to `ActiveSupport::Notifications` with the event's
    # attributes as the payload, and does nothing when ActiveSupport is not loaded.
    module ActiveSupportNotifications
      # @param event [CallEvent] what happened
      # @return [nil]
      def self.call(event)
        ActiveSupport::Notifications.instrument("call.record_similarity", event.to_h) if
          defined?(ActiveSupport::Notifications)
        nil
      end
    end
  end
end
