from dotenv import load_dotenv
from livekit import agents, rtc
from livekit.agents import Agent, AgentSession, JobContext, RoomInputOptions, get_job_context
from livekit.agents.llm import ChatContext, ChatMessage, ImageContent
from livekit.plugins import openai, deepgram, cartesia, silero, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel
import asyncio
import base64

load_dotenv(".env")

class VisionAssistant(Agent):
    def __init__(self) -> None:
        self._latest_frame = None
        self._video_stream = None
        self._tasks = []
        super().__init__(
            instructions="""You are a helpful voice AI assistant with vision capabilities.
            You can see what the user shows you through their camera.
            When users ask about what you see, describe it clearly and helpfully.
            Be conversational and friendly."""
        )
    
    async def on_enter(self):
        """Set up video tracking and image upload when agent joins"""
        room = get_job_context().room
        
        # Set up image upload handler
        def _image_received_handler(reader, participant_identity):
            task = asyncio.create_task(
                self._image_received(reader, participant_identity)
            )
            self._tasks.append(task)
            task.add_done_callback(lambda t: self._tasks.remove(t))
        
        room.register_byte_stream_handler("images", _image_received_handler)
        
        # Find first video track from remote participant (if any)
        if room.remote_participants:
            remote_participant = list(room.remote_participants.values())[0]
            video_tracks = [
                publication.track 
                for publication in remote_participant.track_publications.values() 
                if publication.track and publication.track.kind == rtc.TrackKind.KIND_VIDEO
            ]
            
            if video_tracks:
                print("📹 Video track found, starting video stream...")
                self._create_video_stream(video_tracks[0])
        
        # Watch for new video tracks
        @room.on("track_subscribed")
        def on_track_subscribed(
            track: rtc.Track, 
            publication: rtc.RemoteTrackPublication, 
            participant: rtc.RemoteParticipant
        ):
            if track.kind == rtc.TrackKind.KIND_VIDEO:
                print("📹 New video track subscribed, starting stream...")
                self._create_video_stream(track)
    
    async def on_user_turn_completed(
        self, 
        turn_ctx: ChatContext, 
        new_message: ChatMessage
    ) -> None:
        """Add latest video frame to each user turn"""
        if self._latest_frame:
            print("🖼️  Adding video frame to conversation context")
            new_message.content.append(
                ImageContent(
                    image=self._latest_frame,
                    inference_width=512,  # Resize for faster processing
                    inference_height=512
                )
            )
            self._latest_frame = None
    
    def _create_video_stream(self, track: rtc.Track):
        """Buffer the latest video frame"""
        # Close existing stream if any
        if self._video_stream is not None:
            self._video_stream.close()
        
        # Create new stream
        self._video_stream = rtc.VideoStream(track)
        
        async def read_stream():
            async for event in self._video_stream:
                # Store latest frame (overwrites previous)
                self._latest_frame = event.frame
        
        # Start reading frames
        task = asyncio.create_task(read_stream())
        task.add_done_callback(lambda t: self._tasks.remove(t) if t in self._tasks else None)
        self._tasks.append(task)
    
    async def _image_received(self, reader, participant_identity):
        """Handle uploaded images"""
        print(f"📸 Receiving image from {participant_identity}...")
        
        image_bytes = bytes()
        async for chunk in reader:
            image_bytes += chunk
        
        print(f"✅ Image received ({len(image_bytes)} bytes)")
        
        # Add image to chat context
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.add_message(
            role="user",
            content=[
                "I uploaded an image. Please describe what you see.",
                ImageContent(
                    image=f"data:image/png;base64,{base64.b64encode(image_bytes).decode('utf-8')}"
                )
            ],
        )
        await self.update_chat_ctx(chat_ctx)
        print("🤖 Processing image with AI...")

async def entrypoint(ctx: JobContext):
    await ctx.connect()
    
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=openai.LLM(model="gpt-4o-mini"),  # Supports vision
        tts=deepgram.TTS(model="aura-2-thalia-en"),
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )
    
    await session.start(
        agent=VisionAssistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )
    
    await session.generate_reply(
        instructions="Greet the user and let them know you can see their camera and any images they upload."
    )

if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))