# Deploying the app to Hugging Face Spaces

The `app/` folder is self-contained: app, Dockerfile, requirements, model files, result tables and charts. Hugging Face's built-in Streamlit option is deprecated, so the app uses a **Docker** Space.

## Upload through the website

1. Sign in at huggingface.co and choose **New Space**.
2. Give it a name, choose **Docker** as the SDK, and set it to **Public**.
3. Open **Files**, then **Add file**, then **Upload files**.
4. Upload everything **inside** `app/` (not the folder itself), including `model/`, `results/` and `assets/`. Replace the default `README.md`.
5. Wait for the build to finish, then open the **App** tab.

## Check

Enter genres *Indie, RPG*; tags *Pixel Graphics, Story Rich, 2D*; category *Single-player*; price 14.99; 30 achievements; 6 languages; Windows and Mac. The score should be **72%**.

## Notes

- The app listens on port 8501 (`app_port` in `app/README.md`).
- Keep `scikit-learn==1.6.1`: the saved model was created with that version.
- If the build fails, read the build log in the Space.
