# my-channel-tool

A small personal script that uploads videos to its author's own YouTube channel, edits their details (title, description, thumbnail, subtitles, visibility, playlists) and reads the channel's statistics and comments. It runs on the author's computer, is used only by the author, and is not offered as a service.

## Privacy policy

- **What it accesses:** the videos, subtitles, playlists, comments, channel details and YouTube Analytics of the channel whose owner signs in, through the YouTube API Services.
- **What it stores:** a Google authorization token, the channel's name and the channel's ID, in a folder on the author's computer. It has no server and no database.
- **Who sees the data:** Google, whose API it calls, and the author. The author runs the script with the help of an AI assistant (Claude, by Anthropic), which can see the script's output, such as video titles, statistics and comments. The data is not sold or used for advertising.
- **How to end access:** remove the app at <https://myaccount.google.com/connections>, and delete the folder with the token.

Google's own handling of data is described in the [Google Privacy Policy](https://policies.google.com/privacy).

## Terms of service

- The script is for the author's personal use and comes without any warranty.
- Using it also means accepting the [YouTube Terms of Service](https://www.youtube.com/t/terms).

Questions: [open an issue](https://github.com/lucaslulucaslu/ai-plays-to-the-end/issues).

Last updated: 26 December 2026
