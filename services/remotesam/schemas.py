"""Request and response models for the RemoteSAM grounding service.

No torch, like sam3/schemas.py: the ground_object tool on the Mac builds its requests
and parses the replies with these models.
"""

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from ..common import ImageBase64, Instance

# RemoteSAM reads at most 20 BERT tokens, [CLS] and [SEP] included, and silently cuts
# the rest (embed_sentences in its tasks/code/model.py); that is about 15 English words.
MAX_TOKENS = 20
# Far more than 20 tokens: a longer text is not one description.
MAX_SENTENCE_CHARS = 200


class GroundRequest(BaseModel):
    """Request body for POST /ground."""

    # Unknown fields are errors, as in DetectRequest: "return_masks" here is a typo.
    model_config = ConfigDict(extra="forbid")

    image: ImageBase64
    sentence: str = Field(
        min_length=1,
        max_length=MAX_SENTENCE_CHARS,
        description="One English sentence that singles out the target, e.g. "
        "'the airplane on the far left'.",
    )
    return_mask: bool = Field(
        default=True, description="False returns boxes and scores only."
    )

    @field_validator("sentence")
    @classmethod
    def strip_and_check_sentence(cls, sentence: str) -> str:
        sentence = sentence.strip()
        if not sentence:
            raise ValueError("the sentence is blank")
        # BERT's vocabulary is English: every Chinese character becomes [UNK].
        if not sentence.isascii():
            raise ValueError(f"the sentence must be English: {sentence!r}")
        return sentence


class GroundResponse(BaseModel):
    """Complete response for POST /ground."""

    width: int = Field(gt=0, description="Width of the original image in pixels.")
    height: int = Field(gt=0, description="Height of the original image in pixels.")
    sentence: str = Field(description="The sentence the model read, stripped.")
    tokens: int = Field(
        ge=2,
        description="BERT tokens in the whole sentence, [CLS] and [SEP] included; "
        f"the model reads only the first {MAX_TOKENS}.",
    )
    inference_ms: float = Field(
        ge=0.0,
        description="GPU time for the model and resizing its output; excludes "
        "decoding, tokenizing and finding regions.",
    )
    regions: list[Instance] = Field(
        description="One per connected region of the predicted mask, highest score "
        "first; empty when nothing matches."
    )

    # Computed from tokens, so the two can never disagree; it still appears in the JSON.
    @computed_field
    @property
    def truncated(self) -> bool:
        return self.tokens > MAX_TOKENS
