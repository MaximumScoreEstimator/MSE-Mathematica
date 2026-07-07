import highspy
h = highspy.Highs()
h.readModel("round1m1-1_maxscore.mps")
h.run()
h.writeSolution("sol.txt", 1)   # style 1 writes 'B1 <value>' lines
