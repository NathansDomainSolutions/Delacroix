//! The default exclude list, in the CATPAC tradition.
//!
//! CATPAC users kept long exclude files so that function words and fillers
//! ("only", "who", "could", "said") do not take neuron slots from the content
//! words that carry meaning. With only a short stopword list, a novel's most
//! frequent "concepts" are fillers and the Galileo space fills up with them.
//!
//! First-person words stay listed: in the author's writing they become `SELF`
//! before the list is consulted, and the same holds for second-person words
//! in what significant others say (see [`crate::text::Voice`]).

/// Function words, auxiliaries, contractions and conversational fillers.
pub const EXCLUDE: &str = "\
a about above across after afterwards again against ago ah ain't all almost along already also although always am \
among an and another any anybody anyhow anyone anything anyway anywhere are aren't around as at away \
back be became because become becomes been before behind being below beside besides between beyond both but by \
can can't cannot could couldn't \
did didn't do does doesn't doing don't done down during \
each eh either else enough even ever every everybody everyone everything everywhere except \
far few for from further \
get gets getting go goes going gone gonna got gotten \
had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his how \
however huh \
i i'd i'll i'm i've if in indeed inside instead into is isn't it it'd it'll it's its itself \
just \
least less let let's like \
many may maybe me might mine more most mostly much must my myself \
nah near neither never next no nobody none nor not nothing now nowhere \
of off oh okay ok on once one ones only onto or other others otherwise ought our ours ourselves out outside over own \
per perhaps please \
quite \
rather really \
said same say saying says shall she she'd she'll she's should shouldn't since so some somebody someone something \
sometime sometimes somewhere still such sure \
than that that's the their theirs them themselves then there there's these they they'd they'll they're they've thing \
things this those though through throughout thus till to together too toward towards \
uh um under unless until up upon us \
very via \
was wasn't way we we'd we'll we're we've well were weren't what what's whatever when whenever where whether which \
while who who's whoever whole whom whose why will with within without won't would wouldn't \
yeah yes yet you you'd you'll you're you've your yours yourself yourselves \
asked told tell telling ask asking";

/// The exclude list as words.
pub fn exclude_words() -> Vec<String> {
    EXCLUDE.split_whitespace().map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_is_lowercase_and_unique() {
        let words = exclude_words();
        assert!(words.len() > 300);
        assert!(words.iter().all(|w| *w == w.to_lowercase()));
        let mut sorted = words.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), words.len());
    }
}
