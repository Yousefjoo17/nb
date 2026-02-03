from dependency_injector import containers, providers
from app.services.llm.llm_service import LLMService
from app.services.chat_service import ChatService
from app.services.agent.agent_service import AgentService
from app.services.tts_service import TTSService
from app.services.rag_service import RagService

class Container(containers.DeclarativeContainer):

    config = providers.Configuration()

    # LLM Provider
    llm_service = providers.Singleton(
        LLMService
    )

    # Services
    chat_service = providers.Singleton(
        ChatService,
        llm_service=llm_service
    ) 

    rag_service = providers.Singleton(
        RagService
    )

    agent_service = providers.Singleton(
        AgentService,
        llm_service=llm_service
    )

    tts_service = providers.Singleton(
        TTSService
    )