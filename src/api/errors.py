"""Safe user-facing failures without provider internals or credentials."""


class DocumentProcessingError(Exception):
    pass
