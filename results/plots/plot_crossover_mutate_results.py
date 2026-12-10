import matplotlib.pyplot as plt 
fig, (ax1,ax2) = plt.subplots(1,2,figsize = (15,8))
names1 = [ 'CO_R' ,'CO_A', 'Ar_R' ,'Ar_A', '2point_R','2point_A' 
, 'UF_R','UF_A']
values1 = [21.25,4.64,40.13,3.61,21.25,4.64,40.5,4.64]

ax1.bar(names1,values1)
ax1.set_title('Crossover comparsion - Lower is better')
ax1.set_ylabel('Fitness')



names2 = [ 'mutate_R' ,'mutate_A', 'boundary_R','boundary_A' , 'UF_R','UF_A']
values2 = [41.86,7.97,50.0,7.97,48.98,12.51]

ax2.bar(names2,values2)
ax2.set_title('Mutate comparsion - Lower is better')
ax2.set_ylabel('Fitness')

plt.tight_layout()
plt.show()