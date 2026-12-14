// sampler.hpp: pick the next token from the model's scores.
//
// At the end of every step the model gives one score ("logit") for each of the 50,257 tokens it
// knows. A higher score means "more likely to come next". The sampler turns those scores into
// ONE chosen token id.
//
//   temperature == 0  -> greedy: always take the highest score.
//                        Same input, same output every time. Good for testing.
//   temperature  > 0  -> random, but fair: likely tokens are picked more often.
//                        Lower temperature = safer; higher = more surprising.
//   top_k             -> only the k best-scoring tokens are allowed, so a rare, silly token can
//                        never sneak in.
#pragma once
#include <cmath>    // std::exp
#include <random>   // std::mt19937, std::uniform_real_distribution
#include <vector>

namespace gpt2 {

// The position of the biggest number in scores[0 .. count-1]. ("argmax" in math.)
inline int index_of_largest(const float* scores, int count) {
    int best = 0;
    for (int i = 1; i < count; ++i)
        if (scores[i] > scores[best]) best = i;
    return best;
}

class Sampler {
public:
    // seed = the starting point for the random numbers. Same seed -> same "random" text, which
    // makes runs repeatable while debugging.
    Sampler(float temperature, int top_k, unsigned seed)
        : temperature_(temperature), top_k_(top_k), random_generator_(seed) {}

    // Choose one token id, given one score per token.
    int pick_next_token(const float* scores, int vocab_size) {
        // Greedy: just the best one.
        if (temperature_ <= 0.0f) return index_of_largest(scores, vocab_size);

        // How many candidates to keep (all of them if top_k is 0 or too big).
        const int keep = (top_k_ > 0 && top_k_ < vocab_size) ? top_k_ : vocab_size;

        // STEP 1: collect the candidate token ids into candidates_.
        candidates_.clear();
        if (keep == vocab_size) {
            // Keeping every token: no need to sort them, the wheel in step 3 is fair in any order.
            for (int token = 0; token < vocab_size; ++token) candidates_.push_back(token);
        } else {
            // Keep the `keep` best tokens, sorted best first. We go through every token once:
            //   - if the list is full and this token isn't better than the worst one kept, skip it
            //   - otherwise put it in the list, and slide it left past every worse token,
            //     so the list stays sorted (like sorting a hand of cards)
            // Usually the list fills up quickly with good tokens, so most tokens are skipped at once.
            for (int token = 0; token < vocab_size; ++token) {
                const float score = scores[token];
                const int kept = static_cast<int>(candidates_.size());
                if (kept == keep && score <= scores[candidates_[kept - 1]]) continue;
                if (kept < keep) candidates_.push_back(token);   // room left: add it at the end
                else candidates_[kept - 1] = token;               // full: it replaces the worst one
                int spot = static_cast<int>(candidates_.size()) - 1;
                while (spot > 0 && scores[candidates_[spot - 1]] < score) {   // slide left past worse tokens
                    candidates_[spot] = candidates_[spot - 1];
                    candidates_[spot - 1] = token;
                    --spot;
                }
            }
        }

        // STEP 2: give each candidate a weight with softmax: exp((score - best score) / temperature).
        // Subtracting the best score keeps exp() from overflowing to infinity.
        float best_score = scores[candidates_[0]];
        for (int token : candidates_) if (scores[token] > best_score) best_score = scores[token];
        weights_.resize(candidates_.size());
        float total_weight = 0.0f;
        for (size_t i = 0; i < candidates_.size(); ++i) {
            weights_[i] = std::exp((scores[candidates_[i]] - best_score) / temperature_);
            total_weight += weights_[i];
        }

        // STEP 3: "spin the wheel". Pick a random point between 0 and the total weight, then walk
        // through the candidates until we pass that point. A token with twice the weight owns twice
        // as much of the wheel, so it's picked twice as often.
        // uniform_real_distribution<float>(a, b) turns the generator's raw output into a float between a and b.
        float point = std::uniform_real_distribution<float>(0.0f, total_weight)(random_generator_);
        for (size_t i = 0; i < candidates_.size(); ++i) {
            point -= weights_[i];
            if (point <= 0.0f) return candidates_[i];
        }
        return candidates_.back();   // only reached because of tiny rounding errors
    }

private:
    float temperature_;
    int top_k_;                         // how many of the best tokens to keep (0 = all of them)
    std::mt19937 random_generator_;     // C++'s standard random number generator (the "Mersenne Twister")
    std::vector<int> candidates_;       // the token ids still in the running. Kept between calls so we
    std::vector<float> weights_;        //   don't ask for new memory every time. weights_[i] belongs to candidates_[i].
};

}  // namespace gpt2
