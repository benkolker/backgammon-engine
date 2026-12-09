# Backgammon-Cash.com: rules review and integration decision

_Reviewed 2026-12-04. Sources: the platform's own pages, fetched that day:
[Terms of Service](https://www.backgammon-cash.com/terms-of-service) ("Last Revised on
November 1, 2026"), [Fair Play](https://www.backgammon-cash.com/fair-play),
[FAQ](https://www.backgammon-cash.com/faq), [home page](https://www.backgammon-cash.com/).
Part of the Terms of Service (sections after ~6.3) and of the FAQ and home page could
only be read in summarised form; items marked (summary) should be re-checked against
the live text. This is a reading of public documents, not legal advice._

## What the platform says

| Question | Finding |
|---|---|
| AI-assisted move recommendations during play | **Prohibited.** ToS section 6.4 (summary) bars "automation software (bots)", "backgammon helper applications, artificial intellegence" [sic]. Section 6.5 (summary) lists "software assistance". |
| External engine analysis during play | **Prohibited.** Same clauses. Even the platform's *own* Analysis Tool "is not available, and may not be used, during any live Contest" (ToS 3.7(E), verbatim). |
| Automated gameplay / third-party engine integration | **Prohibited.** Bots, automation, and "robot, spider, crawlers, scraper, or other automatic device" are banned (ToS 6.4, summary). |
| Position import/export, public API, developer program | **Not offered.** Nothing on the pages read mentions an API, developer program, engine integration, or match/position export. Only the dice-roll history in a player's profile is mentioned, with no format given. |
| Analysis after play | The in-platform Analysis Tool is "for your personal learning and for review of completed games and training positions" (ToS 3.7(E)). Use of outside software to study completed games is **not addressed** either way. ToS 6.4 (summary) restricts copying/downloading information from the Services. |
| Enforcement | Real-time monitoring by a third party (5POINT) for "bots and outside software"; penalties up to permanent ban and forfeiture of account funds (ToS 6.5/11.3, summary; home page: "Cheaters are permanently banned"). |
| Who may play | ToS 1.5 bars paid play by "individuals with access to materials or code that could provide an unfair advantage". **Open question for the owner of this engine:** whether that clause covers a player who owns a strong engine. Ask the operator in writing before playing for money. |

## Decision

No integration with Backgammon-Cash.com is permitted, so **none is built**.
bgengine stays a standalone local tool for practice and analysis:

* no browser automation, screen reading, auto-clicking or window overlays;
* no connection to, or scraping of, the platform;
* nothing that hides or disguises engine use.

## What *is* prepared, for permitted uses

The local analysis interface (`python -m bgengine serve`, see API.md) and the
CLI/GUI accept positions typed or pasted by the user (gnubg Position ID or
plain text) and return move and cube recommendations. Legitimate uses here:
offline practice against the engine, studying positions you set up yourself,
and, only if the operator confirms it is allowed, reviewing your own
*completed* games afterwards. Using any of this during a live game on the
platform would break its Terms of Service.

If the operator ever publishes an official API or grants written permission
for a specific integration, record the document and its exact scope here
before writing any integration code, and build only what it allows.

`python -m bgengine see` reads image files you give it. `python -m bgengine assist` reads the
pixels of one visible window and shows advice in a separate window of its own; it sends no input
and draws nothing over the target. It refuses web browsers and anything named backgammon-cash,
and it must not be used on backgammon-cash.com games. Use it only in programs that allow
assistance, such as this project's own window or GNU Backgammon.
