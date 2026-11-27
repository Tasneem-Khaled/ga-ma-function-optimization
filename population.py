from random import uniform

def individual(length,min_value,max_value):
    return [uniform(min_value,max_value) for x in range(length)]

def population(count,length,min_value,max_value):
    return [individual(length,min_value,max_value) for x in range(count)]
