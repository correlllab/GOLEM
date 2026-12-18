"""Keep ownership of an action request until the server answers it."""


def await_acceptance(pending, wait, logger):
    """Cancel a late acceptance asynchronously if the caller has already stopped waiting."""
    def cancel_late(reply):
        """Cancel only this request, even if another goal has since been sent."""
        try:
            handle = reply.result()
            if handle is not None and handle.accepted:
                logger.warn('canceling action accepted after the caller stopped waiting')
                handle.cancel_goal_async().add_done_callback(check_cancel)
        except Exception as exc:
            logger.error(f'late action response or cancel failed: {exc}')

    def check_cancel(reply):
        """Report a refused or failed cancellation without blocking the executor."""
        try:
            response = reply.result()
            if response is None or not response.goals_canceling:
                logger.error('late action cancellation was not confirmed')
        except Exception as exc:
            logger.error(f'late action cancellation failed: {exc}')

    handle = None
    try:
        handle = wait(pending)
        return handle
    finally:
        # add_done_callback also runs for a reply received between timeout and registration.
        if handle is None:
            pending.add_done_callback(cancel_late)
