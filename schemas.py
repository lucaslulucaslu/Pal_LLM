from pydantic import BaseModel, Field
from enum import Enum

class ActionTypes(Enum):
    UP="up"
    DOWN="down"
    LEFT="left"
    RIGHT="right"
    SPACE="space"
    ESC="esc"
    WAIT="wait"

class SingleAction(BaseModel):
    action_type: ActionTypes = Field(description="Action to be taken")

class SingleConversation(BaseModel):
    entity: str = Field(description="Who talked in the conversation")
    sentence: str = Field(description="Sentence extracted from the conversation")

class llm_response(BaseModel):
    action_response: list[SingleAction] = Field(default_factory=list, description="List of actions to be taken in the next move.")
    action_reason:str = Field(description="Reason for the action")
    conversation:list[SingleConversation] =Field(default_factory=list, description="Conversation can be extracted from the image, if any. Otherwise it is None.")
