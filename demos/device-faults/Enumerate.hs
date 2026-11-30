module Main (main) where

import Data.Ratio ((%))

likelihood :: Rational -> [Int] -> Rational
likelihood p groups =
    sum
        [ product [if faulty then p else 1 - p | faulty <- assignment]
            * product (zipWith (reportLikelihood assignment) groups reports)
        | assignment <- sequence (replicate (1 + maximum groups) [False, True])
        ]
  where
    reports = [True, False, False, True]
    reportLikelihood assignment group positive =
        let probability = if assignment !! group then 9 % 10 else 1 % 10
        in if positive then probability else 1 - probability

main :: IO ()
main = do
    let shared = likelihood (1 % 4) [1, 0, 0, 1]
        independent = likelihood (1 % 4) [0, 1, 2, 3]
    if (shared, independent) == (1281 % 10000, 441 % 10000)
        then do
            putStrLn ("shared = " ++ show shared)
            putStrLn ("independent = " ++ show independent)
        else fail "unexpected assignment sum"
