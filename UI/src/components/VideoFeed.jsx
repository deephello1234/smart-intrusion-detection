function VideoFeed() {
    return (
        <div>
            <h2>Live Camera Feed</h2>

            <img
                src="http://localhost:8000/video"
                alt="video"
                width="800"
            />
        </div>
    );
}

export default VideoFeed;