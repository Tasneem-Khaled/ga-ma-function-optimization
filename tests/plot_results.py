import matplotlib.pyplot as plt 
fig, (ax1,ax2) = plt.subplots(1,2,figsize = (10,4))
names1 = [ 'crosssover' , 'arithmetic' , 'two_point' , 'uniform']
values1 = [21.25,40.13,21.25,40.5]

ax1.bar(names1,values1)
ax1.set_title('Crossover comparsion - Lower is better')
ax1.set_ylabel('Fitness')



names2 = [ 'mutate' , 'boundary' , 'uniform']
values2 = [41.86,50.0,48.98]

ax2.bar(names2,values2)
ax2.set_title('Mutate comparsion - Lower is better')
ax2.set_ylabel('Fitness')

plt.tight_layout()
plt.show()