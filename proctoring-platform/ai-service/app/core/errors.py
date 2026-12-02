class PermanentEventError(Exception):

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class TransientEventError(Exception):
    pass


class InvalidAudioError(Exception):
    pass


class AudioToolMissingError(Exception):
    pass


class ServiceUnavailableError(Exception):
    pass
