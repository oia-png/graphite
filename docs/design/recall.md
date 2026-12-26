# Recall: pages of a long conversation read again

With `kv-window` a model attends to the newest cells of a conversation at full resolution and reaches the text behind
them through the archive and the magnifier ([kv-tiers.md](kv-tiers.md)). Recall adds the way a person looks something
up: before a user message is read, the passages its words point to are found in the text behind the window and written
in front of the message, so the model reads them anew.

## Why the pages are read again and not only held

The magnifier can hold any page of the conversation in the card at the exact cells it was read with. That is enough
for a question whose answer stands next to the question's own words. It is not enough for a chain (a name in one place,
the name's town in another, the town's number in a third): with the right pages held at their old places the model
follows hardly any chain, and neither shifting them next to the question nor giving them the seats of the newest cells
changes that. The same pages written beside the question are used as any text there is. So the reading is what helps,
not the finding alone.

Where the engine can read a prompt apart from the conversation, the found pages are also read alone, and the facts they
give are written in front of the message as a note; a model that sees its whole past gets that note and no pages
([side-reading.md](side-reading.md)).

## What it does

`front::Recall` (`include/basalt/front/recall.hpp`, `src/front/recall.cpp`) works on the messages of a request before
the chat template sees them. It needs no model and no card.

1. For the conversation's own pages, a request whose messages fit the window is left alone: one pass over their lengths.
2. The conversation's words are kept in an index that grows with it (`TextIndex`); the last two conversations are held.
   A request continues one of them when its messages begin with the same texts.
3. For a user message that ends behind the window's length, the passages that share its telling words are searched in
   the text the window does not reach. The first half of the budget goes to the words of the message itself, the rest
   to two more hops: the rare words of the sentence that was hit ask for the next passages, which is how a chain is
   followed.
4. The passages are widened to whole sentences and written in front of the message's text, in the conversation's order,
   under one line that says where they come from.

A word counts by how rare it is in this conversation (`log(1 + words / 48 / places)`), nothing when it stands more than
once and at more than one place in 200 (in a library, which may be a few notes: more than 8 times and at more than one
place in 200). A word a chosen passage has already covered counts a quarter for the next ones, so every
telling word gets its place. Case is folded, the Russian yo is read as ye, a word of five letters and more is also
known by its first five so an inflected form finds the others, and scripts without spaces are indexed by pairs of
characters.

## What a conversation keeps

The conversation's pages are a function of its texts and, where there is one, the library, so the same messages get the same pages in the next request
and the K/V held for them goes on. The index holds the messages' own texts, never the pages.

- The last user message has its pages.
- An earlier user message loses them when the next one comes. The request tells the engine where the pages begin
  (`hold=N` in the engine's protocol, bytes of the text or token ids), the read stops there for a checkpoint, before the
  message's header, and that checkpoint is the conversation's anchor: tool calls and their turn ends leave it. The next
  turn goes on from it, so what is read again is the message and its answer, however long the conversation is.
- An earlier message behind which 4,096 tokens or more were read (a tool loop's) keeps them: reading all of that again
  would cost more than the pages take.

Tool results and assistant messages are indexed like the rest, but only user messages ask. A tool result written as a
user message (`<tool_response>`) does not, nor a later system or developer message that the template takes as the user's.

## Settings

`recall-tokens` (a model option of the config, default 1024): tokens of passages in front of one message from each of the
two sources; 0 turns both off, and the side reading with them. The conversation's pages need `kv-window` and a
conversation longer than it, or an engine that reads them alone; `recall-dir` names a library. The server's log says how
many tokens were written and how long the search took. A model whose window keeps every row visible (Mistral 5) gets no
pages of the conversation, only notes: its `--kv-window` moves the older rows to RAM ([far-rows.md](far-rows.md)) instead
of archiving blocks.

## A library

`recall-dir` names a folder of `.txt` and `.md` files that are no part of any conversation. At start they are read one
after another, in the order of their paths, into a second `TextIndex`; the log says the files, bytes, words, time and
memory. Every user message, the first one too, gets the passages of the folder its words point to, found with the same
scoring and chaining, each behind the name of its file (the path under the folder, without the extension), in a part
headed `From the library:`, ahead of the conversation's own pages. The files are UTF-8: one that is not (UTF-16, an ANSI
code page), or whose name is not valid Unicode, is left out with a warning.

What a message gets is a function of its text and the folder, so every user message keeps its passages in all later
requests and the prompt's beginning stays the same. They are part of the conversation's length: with many turns they
add up, `recall-tokens` each, up to half the context for all of them together. A message whose passages would pass
that gets none (the log says so); the earlier ones keep theirs.

The folder's index is built whole: words and their places are counted first and laid into arrays of their size, so the
memory while building stays near what is held. A search walks the places of the asked words from the rarest until their
sum is large, and only looks the commoner ones up in the best passages found by then. Below that sum a search gives
what it would over a text that grew, but for the words of a few places, which always tell here. The folder takes up to
2 GiB of text.

## Limits

- The library's passages may take half the context. In a long conversation the later questions then get none, and one
  whose own text takes more than the other half is refused as any other; the refusal does not name the passages (the
  server's log does). A smaller `recall-tokens` or a new conversation helps.
- In a large library, a passage that holds only common words of a long question is not found, and a chain goes on only
  from words that stand at few places in the whole folder.
- The search knows words, not meaning: a question that shares no telling word with the passage (another language, a
  paraphrase throughout) finds nothing. The magnifier's own choice, by the model's attention, still serves those.
- Pages are quotes without their surroundings; a passage that was corrected later in the conversation can come up
  without the correction, unless the correction shares the words too (ties go to the later passage).
- A client that counts tokens itself does not see the pages; the usage of the reply does.

## Tests

- `front_recall_test` (`tests/front/recall_test.cpp`): folding, inflected forms, scripts without spaces, chains, whole
  sentences, which messages keep their pages, the same pages for the same messages, conversations held side by side; a
  library: its file names, stable turns, both kinds together, an empty folder, a few notes, files that are not UTF-8,
  one needle in a large one.
- `front_server_test`: the place of the pages in the request, as text and as ids; a library's passages over the APIs,
  and none for what no person wrote. `front_config_test`: `recall-dir`'s path. `program_header_tests`: where the read
  stops, and that the checkpoint there outlives a run of tool calls.
- `front_recall_probe` (`tests/front/recall_probe.cpp`): the search over a text and a set of questions, for a benchmark
  to ask how often the passage with the answer is among the pages; given a folder and a JSONL file of questions with
  their quotes, the share of quotes found, the search and build times and the index's size.
