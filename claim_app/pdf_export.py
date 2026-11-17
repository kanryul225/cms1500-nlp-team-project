"""TODO E: render edited shared fields onto an authorized CMS-1500 template."""
from .schema import Field

PDF_EXPORT_READY = False  # Set True only after implementation and visual verification.


def export_pdf(fields: list[Field]) -> bytes:
    """Return PDF bytes reflecting current editor values, including blanks.

    Template and coordinates are not provided yet. Do not label an ordinary
    text report as a CMS-1500. Test with the actual template before enabling.
    """
    raise NotImplementedError("TODO E: implement PDF generation after selecting a CMS-1500 template")
