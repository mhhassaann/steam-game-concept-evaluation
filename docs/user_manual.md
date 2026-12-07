::: title
Steam Game Concept Evaluator
User Manual
For developers, publishers and students who want a quick opinion on a game idea
[Your name]
December 2026
:::

[TOC]

# 1. Introduction

The Steam Game Concept Evaluator is a website that gives an opinion on a game idea **before it is made or released**. You describe the game, and it estimates how likely such a game is to be well received by players on Steam.

**Well received** means that at least 80% of the player reviews are positive, for games with at least 50 reviews.

No programming or statistics knowledge is needed.

# 2. Purpose and what it does

The application compares your idea with about 30,000 games already released on Steam. It gives you:

- an estimated chance that the concept is well received;
- what raised and lowered that estimate;
- a short reading of your description;
- things you could consider adding.

Use it as a second opinion while planning. It cannot judge how good your finished game will be.

# 3. System requirements

| Need | Detail |
|---|---|
| Device | Computer, laptop, tablet or phone (a computer is the most comfortable) |
| Browser | A recent version of Chrome, Edge, Firefox or Safari |
| Internet | Required |
| Account | None |
| Installation | None for the website |
| Language | Descriptions must be written in English |

# 4. Opening the application

Open this address in your browser:

**https://steam-game-concept-evaluation.streamlit.app/**

If nobody has used it for a while, you may see a message that the app is asleep. Press the button to wake it and wait a minute.

## 4.1 Running it on your own computer (optional)

Only needed if you want to run the code yourself. You need Python 3.12 and the project files from https://github.com/mhhassaann/steam-game-concept-evaluation. In the project folder, run:

```
pip install -r app/requirements.txt
streamlit run app/app.py
```

The application then opens at http://localhost:8501.

# 5. Finding your way around

The buttons at the top switch between pages. What you typed on the Evaluate page stays when you visit another page.

| Button | What you find there |
|---|---|
| Evaluate | The form where you test an idea (the starting page) |
| Overview | What the project is and who it is for |
| Data | The game data used, with charts |
| Models | How the computer models were compared |
| Limits | What the score can and cannot tell you |
| Update | Notes on the project's progress |

![The Evaluate page when you first open it](images/01_evaluate.png)

# 6. Entering your game idea

The form has three parts. The panel on the right shows the result.

## 6.1 The pitch

Describe your game as you would on a store page: the premise, what the player does, the setting and the style. Write **at least 100 words** in English. A counter under the box shows how many you have.

- **Use example text** fills the box with a sample description.
- **Surprise me** fills the whole form with a random made-up concept, which is a quick way to try the app.

## 6.2 The game

- **Genres:** press the buttons that apply. Choose at least one.
- **Tags:** pick at least **five** words that describe style and gameplay, such as 2D, Puzzle or Story Rich. You can type to search.
- **Features:** things such as Single-player or controller support.

## 6.3 The release

| Field | What to enter |
|---|---|
| Price in USD | The planned price. Enter 0 for a free game |
| Achievements | How many Steam achievements you plan |
| Supported languages | Number of languages for text and menus |
| Languages with full voice | Number of languages with spoken voice |
| Age rating | Minimum age, or 0 for none |
| Platforms | Windows, Mac and Linux, as planned (at least one) |

![The genre, tag and release fields](images/03_details.png)

# 7. Getting a result

1. Fill in the three parts.
2. Press the **Estimate reception** button.
3. Read the result.
4. Change something and press the button again to compare.

# 8. Understanding the result

## 8.1 The score

![The score panel](images/02_score.png)

| Item | Meaning |
|---|---|
| Large percentage | Estimated chance that a game like yours is well received |
| Small marker | Where a typical game would score |
| Verdict label | **Relatively strong** (65% or more), **Around average** (45% to 64%) or **Risky** (below 45%) |
| N/25 | How many of the 25 most similar past games were well received |
| All games | The share of all games that are well received, about 55% |

A score of 70% means that, of past concepts like this, about 7 in 10 were well received. It is **not** the percentage of positive reviews your game will get.

## 8.2 What moved the score

![Strengths and risks](images/04_what_moved.png)

Green bars are things that raised the estimate compared with a typical game, and red bars lowered it. The numbers are approximate percentage points.

## 8.3 How your description reads

Shows the main themes found in your text, and some words associated with higher or lower scores. Changing words will not change how real players receive your game.

## 8.4 What could be added

![Suggested additions](images/05_suggestions.png)

Tags or features that go with higher scores for similar games, with how many similar games had them. Only add something if it truly describes your game.

# 9. The other pages

## 9.1 Overview

![Overview page](images/06_overview.png)

The question the project answers, who it is for and how it works.

## 9.2 Data

![Data page](images/07_data.png)

Charts about the games used. Press the small buttons to switch topics. Each chart has a sentence explaining it.

## 9.3 Models

![Models page](images/08_models.png)

How different computer methods performed. This is background and is not needed to use the app.

## 9.4 Limits

![Limits page](images/09_limits.png)

Please read this before relying on a score.

## 9.5 Update

![Update page](images/10_update.png)

A log of what changed in the project.

# 10. Common problems

![The message shown when something is missing](images/11_error.png)

| Problem | What to do |
|---|---|
| "Write a description of at least 100 words" | Add more detail until the counter reaches 100 |
| "Choose at least 5 tags" | Add more tags |
| "Choose at least one genre" | Press at least one genre button |
| "Choose at least one platform" | Select Windows, Mac or Linux |
| "Languages with full voice cannot be more than supported languages" | Lower the voiced number or raise the supported number |
| "Too few words the model knows" | Write in English and describe the game itself |
| The page says the app is asleep | Press the wake button and wait about a minute |
| The page stays blank or keeps loading | Refresh the page, check your internet, or try another browser |
| Your entries disappeared | Refreshing or closing the page clears the form; type them again |
| The score barely changes | Small changes often have small effects; try changing genres, tags or price |
| The score looks strange for an unusual idea | The app knows only patterns from past games and is weak on rare combinations |

# 11. Limitations

- The score is an **estimate**, not a promise. The model is right about 7 times in 10.
- It cannot judge the quality of your game, its marketing or its release date.
- It applies to games that get at least 50 reviews. Many games never do.
- Suggestions show patterns, not causes.
- It counts words in your description and does not understand the story.
- Do not base large financial decisions on the score alone.

# 12. Privacy

The app does not ask for an account or personal details. Do not type confidential information about an unannounced game into any public website unless you are comfortable doing so.

# 13. Support and contact

- Report a problem: https://github.com/mhhassaann/steam-game-concept-evaluation/issues
- Contact: [Your name], [Your email address]
