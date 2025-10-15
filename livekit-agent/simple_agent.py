from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, RunContext, JobContext, WorkerOptions, RoomInputOptions
from livekit.agents.llm import function_tool
from livekit.plugins import openai, deepgram, silero, cartesia
from datetime import datetime
from zoneinfo import ZoneInfo
import os

# Load environment variables
load_dotenv(".env")

class Assistant(Agent):
    """Basic voice assistant with Airbnb booking capabilities."""

    def __init__(self):
        super().__init__(
            instructions="""You are mina, a helpful and terse voice assistant that can answer questions and perform tasks.
            Keep your responses concise and natural, as if having a conversation."""
        )
        
    @function_tool
    async def get_current_date_and_time(self, context: RunContext) -> str:
        """Get the current date and time in Lagos timezone."""
        lagos_tz = ZoneInfo("Africa/Lagos")
        current_datetime = datetime.now(lagos_tz).strftime("%B %d, %Y at %I:%M %p")
        return f"The current date and time is {current_datetime}"

async def entrypoint(ctx: agents.JobContext):
    """Entry point for the agent."""

    # Configure the voice pipeline with the essentials
    session = AgentSession(
        stt=cartesia.STT(),
        llm=openai.LLM(model=os.getenv("LLM_CHOICE", "gpt-4.1-mini")),
        tts = cartesia.TTS(),
        vad=silero.VAD.load(),
    )

    # Start the session
    await session.start(
        room=ctx.room,
        agent=Assistant()
    )

    # Generate initial greeting
    await session.generate_reply(
        instructions="Greet the user warmly and ask how you can help."
    )

if __name__ == "__main__":
    # Run the agent
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))