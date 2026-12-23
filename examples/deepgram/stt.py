import datetime
from deepgram import DeepgramClient


# Create Deepgram API key at https://console.deepgram.com/signup?jump=keys
DEEPGRAM_API_KEY = '<API_KEY>'
# Path to a .wav file for transcription
PATH_TO_FILE = '<PATH_TO_WAV_FILE>'


def main():
    # Initializes the Deepgram SDK
    deepgram = DeepgramClient(api_key=DEEPGRAM_API_KEY)
    # Open the audio file
    print(f'{datetime.datetime.now()} - Start transcription')
    with open(PATH_TO_FILE, 'rb') as audio_file:
        buffer_data = audio_file.read()

    response = deepgram.listen.v1.media.transcribe_file(
        request=buffer_data,
        model="nova-3",
        smart_format=True,
        utterances=True,
        punctuate=True,
        diarize=True,
        detect_language=True)

    print(response.model_dump_json(indent=4))
    print(f'{datetime.datetime.now()} - End transcription')


main()
